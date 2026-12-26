//! Mesh-only operations. Node paths use the shared path handle.
use super::{BoundsDesc, Path, Status, Vec3, copy_out, guard};
use loadstar_core::mesh::{MeshWorld, Portal};
pub struct MeshContext(MeshWorld);
macro_rules! input {
    ($p:ident,$n:ident) => {{
        if $n == 0 {
            &[][..]
        } else if $p.is_null() {
            return Status::NullPointer;
        } else {
            unsafe { std::slice::from_raw_parts($p, $n) }
        }
    }};
}
/// Use triangle indices or, with explicit=1, sequential polygon vertex counts and directed portals.
/// # Safety
/// Non-null handles must be live and exclusive during the call. Arrays must have the stated
/// lengths and output pointers must be writable, aligned and disjoint from inputs.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_mesh_context_create(
    v: *const Vec3,
    n: usize,
    indices: *const u32,
    count: usize,
    portals: *const Portal,
    num: usize,
    explicit: u8,
    out: *mut *mut MeshContext,
) -> Status {
    guard(|| {
        if out.is_null() {
            return Status::NullPointer;
        }
        unsafe { *out = std::ptr::null_mut() }
        let vertices = input!(v, n);
        let ids = input!(indices, count);
        let mesh = if explicit == 0 {
            MeshWorld::triangles(vertices, ids)
        } else {
            let mut polys = Vec::new();
            let mut offset = 0;
            for &size in ids {
                let end = offset + size as usize;
                let Some(face) = vertices.get(offset..end) else {
                    return Status::InvalidArgument;
                };
                polys.push(face.to_vec());
                offset = end
            }
            if offset != n {
                return Status::InvalidArgument;
            }
            MeshWorld::polygons(polys, input!(portals, num))
        };
        let Some(m) = mesh else {
            return Status::InvalidArgument;
        };
        unsafe { *out = Box::into_raw(Box::new(MeshContext(m))) }
        Status::Ok
    })
}
/// Consume a mesh handle exactly once.
/// # Safety
/// Non-null handles must be live and exclusive during the call. Arrays must have the stated
/// lengths and output pointers must be writable, aligned and disjoint from inputs.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_mesh_destroy(ctx: *mut MeshContext) -> Status {
    guard(|| {
        if !ctx.is_null() {
            unsafe { drop(Box::from_raw(ctx)) }
        }
        Status::Ok
    })
}
/// Bounded horizontal and vertical projection.
/// # Safety
/// Non-null handles must be live and exclusive during the call. Arrays must have the stated
/// lengths and output pointers must be writable, aligned and disjoint from inputs.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_mesh_project(
    ctx: *const MeshContext,
    p: Vec3,
    h: f32,
    y: f32,
    id: *mut u32,
    q: *mut Vec3,
) -> Status {
    guard(|| {
        let Some(m) = (unsafe { ctx.as_ref() }) else {
            return Status::NullPointer;
        };
        let m = &m.0;
        if id.is_null() || q.is_null() {
            return Status::NullPointer;
        }
        let Some((i, v)) = m.project(p, h, y) else {
            return Status::NoPath;
        };
        unsafe {
            *id = i;
            *q = v
        }
        Status::Ok
    })
}
/// Node position.
/// # Safety
/// Non-null handles must be live and exclusive during the call. Arrays must have the stated
/// lengths and output pointers must be writable, aligned and disjoint from inputs.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_mesh_center(ctx: *const MeshContext, id: u32, q: *mut Vec3) -> Status {
    guard(|| {
        let Some(m) = (unsafe { ctx.as_ref() }) else {
            return Status::NullPointer;
        };
        let m = &m.0;
        if q.is_null() {
            return Status::NullPointer;
        }
        let Some(v) = m.center(id) else {
            return Status::InvalidArgument;
        };
        unsafe { *q = v }
        Status::Ok
    })
}
/// Block a directed crossing or the entire node with to=UINT32_MAX.
/// # Safety
/// Non-null handles must be live and exclusive during the call. Arrays must have the stated
/// lengths and output pointers must be writable, aligned and disjoint from inputs.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_mesh_set_blocked(
    ctx: *mut MeshContext,
    id: u32,
    to: u32,
    value: u8,
) -> Status {
    guard(|| {
        let Some(m) = (unsafe { ctx.as_mut() }) else {
            return Status::NullPointer;
        };
        let m = &mut m.0;
        if m.set_blocked(id, (to != u32::MAX).then_some(to), value != 0)
            .is_some()
        {
            Status::Ok
        } else {
            Status::InvalidArgument
        }
    })
}
/// Search to any target node. Release with ls_path_free.
/// # Safety
/// Non-null handles must be live and exclusive during the call. Arrays must have the stated
/// lengths and output pointers must be writable, aligned and disjoint from inputs.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_mesh_find(
    ctx: *const MeshContext,
    start: u32,
    ids: *const u32,
    n: usize,
    out: *mut *mut Path,
) -> Status {
    guard(|| {
        let Some(m) = (unsafe { ctx.as_ref() }) else {
            return Status::NullPointer;
        };
        let m = &m.0;
        if out.is_null() {
            return Status::NullPointer;
        }
        unsafe { *out = std::ptr::null_mut() }
        let Some(path) = m.find(start, input!(ids, n)) else {
            return Status::NoPath;
        };
        unsafe { *out = Box::into_raw(Box::new(Path(path))) }
        Status::Ok
    })
}
/// Check direct surface traversal.
/// # Safety
/// Non-null handles must be live and exclusive during the call. Arrays must have the stated
/// lengths and output pointers must be writable, aligned and disjoint from inputs.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_mesh_raycast(
    ctx: *const MeshContext,
    start: u32,
    end: u32,
    a: Vec3,
    b: Vec3,
    out: *mut u8,
) -> Status {
    guard(|| {
        let Some(m) = (unsafe { ctx.as_ref() }) else {
            return Status::NullPointer;
        };
        let m = &m.0;
        if out.is_null() {
            return Status::NullPointer;
        }
        unsafe { *out = m.raycast(start, end, a, b) as u8 }
        Status::Ok
    })
}
/// Mesh funnel. Same buffer convention as ls_path_nodes.
/// # Safety
/// Non-null handles must be live and exclusive during the call. Arrays must have the stated
/// lengths and output pointers must be writable, aligned and disjoint from inputs.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_mesh_funnel(
    ctx: *const MeshContext,
    ids: *const u32,
    n: usize,
    a: Vec3,
    b: Vec3,
    buf: *mut Vec3,
    capacity: usize,
    written: *mut usize,
) -> Status {
    guard(|| {
        let Some(m) = (unsafe { ctx.as_ref() }) else {
            return Status::NullPointer;
        };
        let m = &m.0;
        let Some(data) = m.funnel(input!(ids, n), a, b) else {
            return Status::InvalidArgument;
        };
        unsafe { copy_out(&data, buf, capacity, written) }
    })
}
/// Mesh reachable. Same buffer convention as ls_path_nodes.
/// # Safety
/// Non-null handles must be live and exclusive during the call. Arrays must have the stated
/// lengths and output pointers must be writable, aligned and disjoint from inputs.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_mesh_reachable(
    ctx: *const MeshContext,
    start: u32,
    buf: *mut u8,
    capacity: usize,
    written: *mut usize,
) -> Status {
    guard(|| {
        let Some(m) = (unsafe { ctx.as_ref() }) else {
            return Status::NullPointer;
        };
        let m = &m.0;
        let Some(data) = m.center(start).map(|_| {
            m.reachable(start)
                .into_iter()
                .map(u8::from)
                .collect::<Vec<_>>()
        }) else {
            return Status::InvalidArgument;
        };
        unsafe { copy_out(&data, buf, capacity, written) }
    })
}
/// Mesh project_bounds. Same buffer convention as ls_path_nodes.
/// # Safety
/// Non-null handles must be live and exclusive during the call. Arrays must have the stated
/// lengths and output pointers must be writable, aligned and disjoint from inputs.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_mesh_project_bounds(
    ctx: *const MeshContext,
    bounds: BoundsDesc,
    buf: *mut u32,
    capacity: usize,
    written: *mut usize,
) -> Status {
    guard(|| {
        let Some(m) = (unsafe { ctx.as_ref() }) else {
            return Status::NullPointer;
        };
        let m = &m.0;
        let Some(data) = bounds.to_core().and_then(|b| m.project_bounds(&b)) else {
            return Status::InvalidArgument;
        };
        unsafe { copy_out(&data, buf, capacity, written) }
    })
}
