// SPDX-License-Identifier: AGPL-3.0-only
use crate::ast::*;
use crate::error::Result;
use std::collections::HashMap;

/// A node's place in a [`DiGraph`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct NodeIndex(usize);

/// A directed graph that keeps what it is given: nodes, and edges between
/// them with a weight, parallel edges and cycles included.
#[derive(Debug, Clone)]
pub struct DiGraph<N, E> {
    nodes: Vec<N>,
    edges: Vec<(NodeIndex, NodeIndex, E)>,
}

impl<N, E> DiGraph<N, E> {
    pub fn new() -> Self {
        DiGraph { nodes: Vec::new(), edges: Vec::new() }
    }

    pub fn add_node(&mut self, node: N) -> NodeIndex {
        self.nodes.push(node);
        NodeIndex(self.nodes.len() - 1)
    }

    pub fn add_edge(&mut self, from: NodeIndex, to: NodeIndex, weight: E) {
        self.edges.push((from, to, weight));
    }

    /// The sources of the edges into `node`, the edge added last first, a
    /// source once for each edge from it.
    pub fn incoming(&self, node: NodeIndex) -> impl Iterator<Item = NodeIndex> + '_ {
        self.edges.iter().rev().filter(move |(_, to, _)| *to == node).map(|(from, _, _)| *from)
    }

    pub fn node_count(&self) -> usize {
        self.nodes.len()
    }

    pub fn edge_count(&self) -> usize {
        self.edges.len()
    }
}

impl<N, E> Default for DiGraph<N, E> {
    fn default() -> Self {
        Self::new()
    }
}

impl<N, E> std::ops::Index<NodeIndex> for DiGraph<N, E> {
    type Output = N;
    fn index(&self, i: NodeIndex) -> &N {
        &self.nodes[i.0]
    }
}

#[derive(Debug, Clone)]
pub struct DagNode {
    pub label: String,
    pub expr: Option<Expr>,
}

pub struct RhoDag {
    pub graph: DiGraph<DagNode, String>,
    pub node_map: HashMap<String, NodeIndex>,
}

impl RhoDag {
    pub fn build(block: &ToposBlock) -> Result<Self> {
        let mut graph = DiGraph::new();
        let mut node_map = HashMap::new();

        // 1. Register declaration nodes
        for stmt in &block.statements {
            match stmt {
                Statement::SpaceDef(decl) => {
                    let idx = graph.add_node(DagNode {
                        label: decl.name.clone(),
                        expr: None,
                    });
                    node_map.insert(decl.name.clone(), idx);
                }
                Statement::ExtBind(bind) => {
                    let idx = graph.add_node(DagNode {
                        label: format!("&[{:#X}]:{}", bind.address, bind.space.name),
                        expr: None,
                    });
                    node_map.insert(bind.space.name.clone(), idx);
                }
                _ => {}
            }
        }

        // 2. Build directed edges from flow statements (→) and iterations (⇒),
        // a loop's prelude flows included.
        // A walk's item comes from the space it walks, and each history
        // from the space it keeps: edges with no expression of their own.
        let mut walk_reads: Vec<(Expr, String)> = Vec::new();
        for stmt in &block.statements {
            if let Statement::Walk { source, item, kept, .. } = stmt {
                walk_reads.push((Expr::Var(source.clone()), item.clone()));
                for (step, history) in kept {
                    walk_reads.push((Expr::Var(step.clone()), history.clone()));
                }
            }
        }
        let mut edges: Vec<(&Expr, String, &str)> = Vec::new();
        for (src, target) in &walk_reads {
            edges.push((src, target.clone(), "walk"));
        }
        for stmt in &block.statements {
            match stmt {
                Statement::Flow { src, target } => edges.push((
                    src,
                    match target {
                        FlowTarget::Var(name) => name.clone(),
                        FlowTarget::Equilibrium => "EQUILIBRIUM(=)".to_string(),
                    },
                    "flow",
                )),
                Statement::Iterate { prelude, src, target } => {
                    for flow in prelude {
                        if let Statement::Flow {
                            src,
                            target: FlowTarget::Var(t),
                        } = flow
                        {
                            edges.push((src, t.clone(), "iterate"));
                        }
                    }
                    edges.push((src, target.clone(), "iterate"));
                }
                Statement::Walk { body, .. } => {
                    for flow in body {
                        if let Statement::Flow { src, target: FlowTarget::Var(t) } = flow {
                            edges.push((src, t.clone(), "walk"));
                        }
                    }
                }
                _ => {}
            }
        }
        for (src, target_label, kind) in edges {

            let target_idx = *node_map.entry(target_label.clone()).or_insert_with(|| {
                graph.add_node(DagNode {
                    label: target_label.clone(),
                    expr: Some(src.clone()),
                })
            });

            // An iteration feeds on itself; the cycle is the point, and the
            // trace below knows not to follow it forever.
            let dependencies = extract_dependencies(src);
            for dep in dependencies {
                if let Some(&dep_idx) = node_map.get(&dep) {
                    graph.add_edge(dep_idx, target_idx, kind.to_string());
                }
            }
        }

        Ok(Self { graph, node_map })
    }

    /// `$ Audit Tracer`: Topological reverse traversal & DAG log tree output
    pub fn print_audit_trace(&self) -> String {
        let mut out = String::new();
        out.push_str("====================================================\n");
        out.push_str("   ρ (RHO) Language - Active Audit DAG Trace ($)\n");
        out.push_str("====================================================\n");

        if let Some(&eq_idx) = self.node_map.get("EQUILIBRIUM(=)") {
            let mut path = Vec::new();
            let mut shown = std::collections::HashSet::new();
            self.trace_recursive(eq_idx, 0, &mut out, &mut path, &mut shown);
        } else {
            out.push_str("[WARNING] EQUILIBRIUM(=) node not found.\n");
        }

        out.push_str("====================================================\n");
        out
    }

    fn trace_recursive(
        &self,
        node_idx: NodeIndex,
        indent: usize,
        out: &mut String,
        path: &mut Vec<NodeIndex>,
        shown: &mut std::collections::HashSet<NodeIndex>,
    ) {
        let node = &self.graph[node_idx];
        let pad = "  ".repeat(indent);
        // Only a node on the path down to here feeds on itself. One already
        // printed elsewhere — INPUT read by two flows — was reported as a
        // loop too, when it was only shared.
        if path.contains(&node_idx) {
            out.push_str(&format!("{}[Node] {} (⇒ feeds on itself)\n", pad, node.label));
            return;
        }
        if !shown.insert(node_idx) {
            out.push_str(&format!("{}[Node] {} (shown above)\n", pad, node.label));
            return;
        }
        out.push_str(&format!("{}[Node] {}\n", pad, node.label));

        if let Some(ref expr) = node.expr {
            out.push_str(&format!("{}  └─ Expr: {:?}\n", pad, expr));
        }

        path.push(node_idx);
        for parent in self.graph.incoming(node_idx) {
            self.trace_recursive(parent, indent + 1, out, path, shown);
        }
        path.pop();
    }

}

fn extract_dependencies(expr: &Expr) -> Vec<String> {
    let mut deps = Vec::new();
    match expr {
        Expr::Var(name) => {
            if name != "𝜏" && name != "τ" {
                deps.push(name.clone());
            }
        }
        Expr::Shift { operand: inner, .. }
        | Expr::Reduce { operand: inner, .. }
        | Expr::Scan { operand: inner, .. }
        | Expr::Builtin { operand: inner, .. }
        | Expr::Lift { operand: inner, .. }
        | Expr::Index { operand: inner, .. }
        | Expr::Rotate { operand: inner, .. }
        | Expr::Reverse { operand: inner, .. }
        | Expr::Reshape { operand: inner, .. }
        | Expr::Transpose { operand: inner, .. }
        | Expr::Take { operand: inner, .. }
        | Expr::Drop { operand: inner, .. }
        | Expr::Grade { operand: inner, .. }
        | Expr::AuditTrace(inner) => {
            deps.extend(extract_dependencies(inner));
        }
        Expr::BinaryOp { lhs, rhs, .. } | Expr::Gather { index: lhs, operand: rhs } => {
            deps.extend(extract_dependencies(lhs));
            deps.extend(extract_dependencies(rhs));
        }
        Expr::Pick { mask, then, other } => {
            for part in [mask, then, other] {
                deps.extend(extract_dependencies(part));
            }
        }
        Expr::Call { args, .. } => {
            for arg in args {
                deps.extend(extract_dependencies(arg));
            }
        }
        Expr::Number(_) => {}
    }
    deps
}
