//! Convex, height-aware XZ navigation surfaces. A context owns one baked agent mesh.
use crate::geometry::{Bounds, Vec3};
use crate::graph::{self, Edge, Graph, NodeId, Path, Query};
use std::collections::{HashMap, HashSet};

const EPS: f32 = 1e-5;
fn cross(a: Vec3, b: Vec3, c: Vec3) -> f32 {
    (b.x - a.x) * (c.z - a.z) - (b.z - a.z) * (c.x - a.x)
}
fn mix(a: Vec3, b: Vec3, t: f32) -> Vec3 {
    let d = b - a;
    a + Vec3::new(d.x * t, d.y * t, d.z * t)
}
fn finite(p: Vec3) -> bool {
    p.length().is_finite()
}
fn edges(p: &[Vec3]) -> impl Iterator<Item = (Vec3, Vec3)> + '_ {
    p.iter().copied().zip(p.iter().copied().cycle().skip(1))
}
fn nearest(p: Vec3, a: Vec3, b: Vec3) -> Vec3 {
    let d = b - a;
    let v = p - a;
    mix(
        a,
        b,
        ((d.x * v.x + d.z * v.z) / (d.x * d.x + d.z * d.z)).clamp(0., 1.),
    )
}
struct Face {
    v: Vec<Vec3>,
    center: Vec3,
}
impl Face {
    fn new(mut v: Vec<Vec3>) -> Option<Self> {
        if v.len() < 3 || !v.iter().all(|&p| finite(p)) {
            return None;
        }
        if edges(&v).map(|(a, b)| cross(v[0], a, b)).sum::<f32>() < 0. {
            v.reverse()
        }
        let mut center = v[0];
        for (i, (a, b)) in edges(&v).enumerate() {
            if (a - b).horizontal_length() < EPS || v.iter().any(|&p| cross(a, b, p) < -EPS) {
                return None;
            }
            center = mix(center, a, 1. / (i + 1) as f32);
        }
        if edges(&v).any(|(a, b)| cross(a, b, center) <= 0.) {
            return None;
        }
        Some(Self { v, center })
    }
    fn project(&self, p: Vec3) -> Vec3 {
        let a = self.v[0];
        for w in self.v[1..].windows(2) {
            let (b, c) = (w[0], w[1]);
            let area = cross(a, b, c);
            if area <= 0. {
                continue;
            }
            let u = cross(a, p, c) / area;
            let v = cross(a, b, p) / area;
            if u >= 0. && v >= 0. && u + v <= 1. {
                return Vec3::new(p.x, a.y + (b.y - a.y) * u + (c.y - a.y) * v, p.z);
            }
        }
        edges(&self.v)
            .map(|(a, b)| nearest(p, a, b))
            .min_by(|a, b| {
                (*a - p)
                    .horizontal_length()
                    .total_cmp(&(*b - p).horizontal_length())
            })
            .unwrap()
    }
    fn boundary(&self, a: Vec3, b: Vec3) -> bool {
        edges(&self.v).any(|(u, v)| {
            (nearest(a, u, v) - a).length() < EPS && (nearest(b, u, v) - b).length() < EPS
        })
    }
}

struct Tree {
    lo: Vec3,
    hi: Vec3,
    children: Option<Box<[Tree; 2]>>,
    ids: Vec<NodeId>,
}
impl Tree {
    fn build(f: &[Face], mut ids: Vec<NodeId>) -> Self {
        let mut lo = f[ids[0] as usize].center;
        let mut hi = lo;
        for p in ids.iter().flat_map(|&i| &f[i as usize].v) {
            lo = Vec3::new(lo.x.min(p.x), lo.y.min(p.y), lo.z.min(p.z));
            hi = Vec3::new(hi.x.max(p.x), hi.y.max(p.y), hi.z.max(p.z));
        }
        let children = if ids.len() > 8 {
            let key = |i: &NodeId| {
                let c = f[*i as usize].center;
                if hi.x - lo.x > hi.z - lo.z { c.x } else { c.z }
            };
            let mid = ids.len() / 2;
            ids.select_nth_unstable_by(mid, |a, b| key(a).total_cmp(&key(b)).then(a.cmp(b)));
            let right = ids.split_off(mid);
            Some(Box::new([
                Self::build(f, std::mem::take(&mut ids)),
                Self::build(f, right),
            ]))
        } else {
            None
        };
        Self {
            lo,
            hi,
            children,
            ids,
        }
    }
    fn visit(&self, p: Vec3, r: Vec3, op: &mut impl FnMut(NodeId)) {
        let a = p - r;
        let b = p + r;
        if self.lo.x > b.x
            || self.lo.y > b.y
            || self.lo.z > b.z
            || self.hi.x < a.x
            || self.hi.y < a.y
            || self.hi.z < a.z
        {
            return;
        }
        if let Some(c) = &self.children {
            for t in c.iter() {
                t.visit(p, r, op)
            }
        } else {
            for &id in &self.ids {
                op(id)
            }
        }
    }
}

/// Directed crossing. A link uses a and b as departure and arrival points.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct Portal {
    pub from: u32,
    pub to: u32,
    pub a: Vec3,
    pub b: Vec3,
    pub link_id: u64,
    pub cost: f32,
    pub is_link: u8,
}
pub struct MeshWorld {
    faces: Vec<Face>,
    tree: Tree,
    adj: Vec<Vec<Portal>>,
    disabled: HashSet<(u32, u32)>,
    blocked: HashSet<u32>,
    links: bool,
}
impl Graph for MeshWorld {
    fn node_count(&self) -> usize {
        self.faces.len()
    }
    fn neighbors(&self, id: u32, out: &mut Vec<Edge>) {
        for p in &self.adj[id as usize] {
            if self.open(id, p.to) {
                out.push(if p.is_link != 0 {
                    Edge::link(p.to, p.cost, p.link_id)
                } else {
                    Edge::step(
                        p.to,
                        (self.faces[id as usize].center - self.faces[p.to as usize].center)
                            .length(),
                    )
                })
            }
        }
    }
    fn heuristic(&self, a: u32, b: u32) -> f32 {
        if self.links {
            0.
        } else {
            (self.faces[a as usize].center - self.faces[b as usize].center).length()
        }
    }
}
impl MeshWorld {
    /// Exact shared edges only. Use explicit portals for split edges or coincident disconnected surfaces.
    pub fn triangles(v: &[Vec3], indices: &[u32]) -> Option<Self> {
        if !indices.len().is_multiple_of(3) {
            return None;
        }
        let polys = indices
            .as_chunks::<3>()
            .0
            .iter()
            .map(|t| t.iter().map(|&i| v.get(i as usize).copied()).collect())
            .collect::<Option<Vec<Vec<_>>>>()?;
        let mut mesh = Self::polygons(polys, &[])?;
        let key = |v: Vec3| [v.x, v.y, v.z].map(|x| if x == 0. { 0 } else { x.to_bits() });
        let mut table = HashMap::new();
        for (i, f) in mesh.faces.iter().enumerate() {
            for (a, b) in edges(&f.v) {
                let mut pair = [key(a), key(b)];
                pair.sort();
                let ids = table.entry(pair).or_insert(Vec::new());
                ids.push((i as u32, a, b));
            }
        }
        for group in table.values() {
            if let &[(i, a, b), (j, c, d)] = group.as_slice()
                && a == d
                && b == c
            {
                for (from, to, a, b) in [(i, j, a, b), (j, i, c, d)] {
                    mesh.adj[from as usize].push(Portal {
                        from,
                        to,
                        a,
                        b,
                        is_link: 0,
                        link_id: 0,
                        cost: 0.,
                    })
                }
            }
        }
        for row in &mut mesh.adj {
            row.sort_by_key(|p| p.to)
        }
        Some(mesh)
    }
    pub fn polygons(polys: Vec<Vec<Vec3>>, portals: &[Portal]) -> Option<Self> {
        let faces = polys
            .into_iter()
            .map(Face::new)
            .collect::<Option<Vec<_>>>()?;
        let n = u32::try_from(faces.len()).ok()?;
        if n == 0 {
            return None;
        }
        let tree = Tree::build(&faces, (0..n).collect());
        let mut adj = vec![Vec::<Portal>::new(); faces.len()];
        let mut links = false;
        for &p in portals {
            let a = faces.get(p.from as usize)?;
            let b = faces.get(p.to as usize)?;
            let row = &mut adj[p.from as usize];
            if p.from == p.to || !finite(p.a) || !finite(p.b) || row.iter().any(|q| q.to == p.to) {
                return None;
            }
            if p.is_link == 0 {
                if (p.a - p.b).horizontal_length() < EPS
                    || !a.boundary(p.a, p.b)
                    || !b.boundary(p.a, p.b)
                    || cross(p.a, p.b, a.center) * cross(p.a, p.b, b.center) >= 0.
                {
                    return None;
                }
            } else {
                if !p.cost.is_finite()
                    || p.cost < 0.
                    || (a.project(p.a) - p.a).length() > EPS
                    || (b.project(p.b) - p.b).length() > EPS
                {
                    return None;
                }
                links = true
            }
            row.push(p)
        }
        Some(Self {
            faces,
            tree,
            adj,
            links,
            blocked: HashSet::new(),
            disabled: HashSet::new(),
        })
    }
    pub fn center(&self, id: u32) -> Option<Vec3> {
        Some(self.faces.get(id as usize)?.center)
    }
    pub fn project(&self, p: Vec3, h: f32, y: f32) -> Option<(u32, Vec3)> {
        if !finite(p) || !h.is_finite() || !y.is_finite() || h < 0. || y < 0. {
            return None;
        }
        let mut best = None;
        let mut score = (f32::INFINITY, u32::MAX);
        self.tree.visit(p, Vec3::new(h, y, h), &mut |id| {
            let q = self.faces[id as usize].project(p);
            let d = q - p;
            if d.horizontal_length() <= h && d.y.abs() <= y && (d.length(), id) < score {
                score = (d.length(), id);
                best = Some((id, q))
            }
        });
        best
    }
    pub fn set_blocked(&mut self, id: u32, to: Option<u32>, value: bool) -> Option<()> {
        self.center(id)?;
        if let Some(t) = to {
            self.portal(id, t)?;
            if value {
                self.disabled.insert((id, t));
            } else {
                self.disabled.remove(&(id, t));
            }
        } else if value {
            self.blocked.insert(id);
        } else {
            self.blocked.remove(&id);
        }
        Some(())
    }
    fn open(&self, a: u32, b: u32) -> bool {
        !self.blocked.contains(&a) && !self.blocked.contains(&b) && !self.disabled.contains(&(a, b))
    }
    fn portal(&self, a: u32, b: u32) -> Option<&Portal> {
        self.adj.get(a as usize)?.iter().find(|p| p.to == b)
    }
    pub fn find(&self, start: u32, goals: &[u32]) -> Option<Path> {
        if self.blocked.contains(&start) {
            return None;
        }
        graph::astar_query(
            self,
            &Query {
                start,
                goals,
                is_blocked: &|n| self.blocked.contains(&n),
            },
        )
    }
    pub fn reachable(&self, start: u32) -> Vec<bool> {
        if self.blocked.contains(&start) {
            return vec![false; self.faces.len()];
        }
        graph::flood_fill(self, start, &|_| false)
    }
    /// Split the string pull at every directed link. Endpoints are never implicitly snapped.
    pub fn funnel(&self, nodes: &[u32], start: Vec3, end: Vec3) -> Option<Vec<Vec3>> {
        if !finite(start) || !finite(end) {
            return None;
        }
        for (&id, p) in [(nodes.first()?, start), (nodes.last()?, end)] {
            if self.blocked.contains(&id)
                || (self.faces.get(id as usize)?.project(p) - p).length() > 0.001
            {
                return None;
            }
        }
        let mut out = vec![start];
        let mut gates = Vec::new();
        for w in nodes.windows(2) {
            let p = self.portal(w[0], w[1])?;
            if !self.open(w[0], w[1]) {
                return None;
            }
            if p.is_link != 0 {
                pull(&mut out, &mut gates, p.a);
                out.push(p.b);
                gates.clear();
            } else if cross(p.a, p.b, self.center(w[0])?) > 0. {
                gates.push((p.b, p.a))
            } else {
                gates.push((p.a, p.b))
            }
        }
        pull(&mut out, &mut gates, end);
        Some(out)
    }
}

// Tighten the left and right legs until one crosses the other. Restart at the emitted corner.
fn pull(out: &mut Vec<Vec3>, gates: &mut Vec<(Vec3, Vec3)>, end: Vec3) {
    gates.push((end, end));
    let mut apex = *out.last().unwrap();
    let (mut left, mut right) = (apex, apex);
    let (mut li, mut ri, mut i) = (0, 0, 0);
    while i < gates.len() {
        let (l, r) = gates[i];
        if cross(apex, right, r) >= 0. {
            if apex == right || apex == left || cross(apex, left, r) < 0. {
                right = r;
                ri = i
            } else {
                out.push(left);
                apex = left;
                right = apex;
                i = li + 1;
                continue;
            }
        }
        if cross(apex, left, l) <= 0. {
            if apex == left || apex == right || cross(apex, right, l) > 0. {
                left = l;
                li = i
            } else {
                out.push(right);
                apex = right;
                left = apex;
                i = ri + 1;
                continue;
            }
        }
        i += 1
    }
    if out.last() != Some(&end) {
        out.push(end)
    }
}

impl MeshWorld {
    /// Traverse only portals intersecting the directed segment, including vertices shared by several faces.
    pub fn raycast(&self, start: u32, end: u32, a: Vec3, b: Vec3) -> bool {
        if !finite(a) || !finite(b) || self.blocked.contains(&start) {
            return false;
        }
        for (id, p) in [(start, a), (end, b)] {
            if self
                .faces
                .get(id as usize)
                .is_none_or(|f| (f.project(p) - p).length() > 0.001)
            {
                return false;
            }
        }
        let mut entered = vec![f32::INFINITY; self.faces.len()];
        entered[start as usize] = 0.;
        let mut stack = vec![start];
        while let Some(i) = stack.pop() {
            if i == end {
                return true;
            }
            for p in &self.adj[i as usize] {
                if p.is_link != 0 || !self.open(i, p.to) {
                    continue;
                }
                let u = cross(a, b, p.a);
                let v = cross(a, b, p.b);
                if u * v > 0. {
                    continue;
                }
                let x = cross(p.a, p.b, a);
                let y = cross(p.a, p.b, b);
                if x * y > 0. {
                    continue;
                }
                let t = if x == y {
                    let d = b - a;
                    let param = |q: Vec3| {
                        if d.x.abs() > d.z.abs() {
                            (q.x - a.x) / d.x
                        } else {
                            (q.z - a.z) / d.z
                        }
                    };
                    if d.horizontal_length() == 0. {
                        if (nearest(a, p.a, p.b) - a).horizontal_length() > EPS {
                            continue;
                        }
                        0.
                    } else {
                        let l = param(p.a);
                        let r = param(p.b);
                        let t = l.min(r).max(entered[i as usize]);
                        if t > l.max(r) || t > 1. {
                            continue;
                        }
                        t
                    }
                } else {
                    x / (x - y)
                };
                if t + EPS >= entered[i as usize] && t < entered[p.to as usize] {
                    entered[p.to as usize] = t;
                    stack.push(p.to)
                }
            }
        }
        false
    }
    /// Project world-space bounds. Grid rectangles are never interpreted as world geometry.
    pub fn project_bounds(&self, bounds: &Bounds) -> Option<Vec<u32>> {
        let (p, e) = match *bounds {
            Bounds::Point(p) => {
                return Some(
                    self.project(p, EPS, EPS)
                        .map(|x| vec![x.0])
                        .unwrap_or_default(),
                );
            }
            Bounds::Box { center, extents } => (center, extents),
            Bounds::Sphere { center, radius } => (center, Vec3::new(radius, radius, radius)),
            _ => return None,
        };
        if !finite(p) || !finite(e) || e.x < 0. || e.y < 0. || e.z < 0. {
            return None;
        }
        let mut out = Vec::new();
        self.tree.visit(p, e, &mut |id| {
            let f = &self.faces[id as usize];
            if let Bounds::Sphere { radius, .. } = *bounds {
                let dot = |a: Vec3, b: Vec3| a.x * b.x + a.y * b.y + a.z * b.z;
                let a = f.v[0];
                let b = f.v[1] - a;
                let c = f.center - a;
                let n = Vec3::new(
                    b.y * c.z - b.z * c.y,
                    b.z * c.x - b.x * c.z,
                    b.x * c.y - b.y * c.x,
                );
                let q = mix(p, p + n, -dot(n, p - a) / dot(n, n));
                if ((q - p).length() <= radius && edges(&f.v).all(|(u, v)| cross(u, v, q) >= 0.))
                    || edges(&f.v).any(|(a, b)| {
                        let d = b - a;
                        (mix(a, b, (dot(p - a, d) / dot(d, d)).clamp(0., 1.)) - p).length()
                            <= radius
                    })
                {
                    out.push(id)
                }
            } else {
                let mut poly = f.v.clone();
                for axis in 0..3 {
                    let coord = |q: Vec3| [q.x, q.y, q.z][axis];
                    for sign in [-1., 1.] {
                        let dist = |q: Vec3| sign * coord(q - p) - coord(e);
                        let mut next = Vec::new();
                        for (a, b) in edges(&poly) {
                            let x = dist(a);
                            let y = dist(b);
                            if x <= 0. {
                                next.push(a)
                            }
                            if (x <= 0.) != (y <= 0.) {
                                next.push(mix(a, b, x / (x - y)))
                            }
                        }
                        poly = next;
                    }
                }
                if !poly.is_empty() {
                    out.push(id)
                }
            }
        });
        out.sort_unstable();
        Some(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn v(x: f32, z: f32) -> Vec3 {
        Vec3::new(x, 0., z)
    }
    fn room(x: f32, z: f32) -> Vec<Vec3> {
        vec![v(x, z), v(x + 1., z), v(x + 1., z + 1.), v(x, z + 1.)]
    }
    #[test]
    fn corner() {
        let mut a = Portal {
            from: 0,
            to: 1,
            a: v(1., 0.),
            b: v(1., 1.),
            is_link: 0,
            cost: 0.,
            link_id: 0,
        };
        let b = Portal {
            from: 1,
            to: 2,
            a: v(1., 1.),
            b: v(2., 1.),
            ..a
        };
        let p = v(0.2, 0.8);
        let q = v(1.2, 1.8);
        let rooms = vec![room(0., 0.), room(1., 0.), room(1., 1.)];
        let mut m = MeshWorld::polygons(rooms.clone(), &[a, b]).unwrap();
        let path = m.find(0, &[2]).unwrap();
        assert_eq!(m.funnel(&path.nodes, p, q).unwrap(), vec![p, v(1., 1.), q]);
        assert!(!m.raycast(0, 2, p, q));
        assert!(m.raycast(0, 1, p, v(1.5, 0.5)));
        assert!(m.find(2, &[0]).is_none());
        m.set_blocked(1, None, true).unwrap();
        assert!(!m.reachable(0)[2]);
        a.is_link = 1;
        a.link_id = 42;
        a.a = p;
        a.b = v(1.5, 0.5);
        let m = MeshWorld::polygons(rooms, &[a, b]).unwrap();
        assert_eq!(m.find(0, &[2]).unwrap().links, vec![(1, 42)]);
        assert!(m.funnel(&[0, 1, 2], p, q).unwrap().contains(&a.b));
    }
    #[test]
    fn floors() {
        let mut vtx = room(-1., -1.);
        vtx.extend(
            room(-1., -1.)
                .into_iter()
                .map(|p| p + Vec3::new(0., 3., 0.)),
        );
        let m = MeshWorld::triangles(&vtx, &[0, 1, 2, 0, 2, 3, 4, 5, 6, 4, 6, 7]).unwrap();
        assert_eq!(m.reachable(0), vec![true, true, false, false]);
        assert!(m.project(Vec3::new(-0.2, 2., -0.3), 0., 0.1).is_none());
        assert_eq!(
            m.project_bounds(&Bounds::Sphere {
                center: v(-0.5, -0.5),
                radius: 0.1
            })
            .unwrap(),
            vec![0, 1]
        );
        assert!(MeshWorld::triangles(&vtx, &[0, 0, 1]).is_none());
    }
}
