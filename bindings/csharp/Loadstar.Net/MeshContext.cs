using System;
using System.Runtime.InteropServices;
using Microsoft.Win32.SafeHandles;

namespace Loadstar;

[StructLayout(LayoutKind.Sequential)]
public struct Portal
{
    public uint From, To;
    public Vec3 A, B;
    public ulong LinkId;
    public float Cost;
    public byte IsLink;
}

internal sealed class MeshHandle : SafeHandleZeroOrMinusOneIsInvalid
{
    public MeshHandle() : base(true) { }
    protected override bool ReleaseHandle() => MeshNative.ls_mesh_destroy(handle) == Status.Ok;
}

internal static class MeshNative
{
    const string Lib = "loadstar";
    [DllImport(Lib,CallingConvention=CallingConvention.Cdecl)] internal static extern Status ls_mesh_context_create(Vec3[] v, UIntPtr n, uint[] indices, UIntPtr count, Portal[] portals, UIntPtr num, byte mode, out MeshHandle result);
    [DllImport(Lib,CallingConvention=CallingConvention.Cdecl)] internal static extern Status ls_mesh_destroy(IntPtr ctx);
    [DllImport(Lib,CallingConvention=CallingConvention.Cdecl)] internal static extern Status ls_mesh_project(MeshHandle ctx, Vec3 p, float h, float y, out uint id, out Vec3 q);
    [DllImport(Lib,CallingConvention=CallingConvention.Cdecl)] internal static extern Status ls_mesh_center(MeshHandle ctx, uint id, out Vec3 q);
    [DllImport(Lib,CallingConvention=CallingConvention.Cdecl)] internal static extern Status ls_mesh_set_blocked(MeshHandle ctx, uint id, uint to, byte value);
    [DllImport(Lib,CallingConvention=CallingConvention.Cdecl)] internal static extern Status ls_mesh_find(MeshHandle ctx, uint start, uint[] ids, UIntPtr n, out PathHandle result);
    [DllImport(Lib,CallingConvention=CallingConvention.Cdecl)] internal static extern Status ls_mesh_raycast(MeshHandle ctx, uint start, uint end, Vec3 a, Vec3 b, out byte result);
    [DllImport(Lib,CallingConvention=CallingConvention.Cdecl)] internal static extern Status ls_mesh_funnel(MeshHandle ctx, uint[] ids, UIntPtr n, Vec3 a, Vec3 b, Vec3[]? buf, UIntPtr capacity, out UIntPtr written);
    [DllImport(Lib,CallingConvention=CallingConvention.Cdecl)] internal static extern Status ls_mesh_reachable(MeshHandle ctx, uint start, byte[]? buf, UIntPtr capacity, out UIntPtr written);
    [DllImport(Lib,CallingConvention=CallingConvention.Cdecl)] internal static extern Status ls_mesh_project_bounds(MeshHandle ctx, Bounds bounds, uint[]? buf, UIntPtr capacity, out UIntPtr written);
}

/// <summary>One baked agent surface. Positions use Y for height. Serialize calls per instance.</summary>
public sealed class MeshContext : IDisposable
{
    private readonly MeshHandle handle;
    private MeshContext(Vec3[] vertices, uint[] indices, Portal[] portals, byte mode)
    {
        Library.CheckAbi();
        MeshNative.ls_mesh_context_create(vertices, (UIntPtr)vertices.Length, indices, (UIntPtr)indices.Length,
            portals, (UIntPtr)portals.Length, mode, out handle).ThrowIfError("mesh_create");
    }

    public static MeshContext FromTriangles(Vec3[] vertices, uint[] indices)
        => new(vertices, indices, Array.Empty<Portal>(), 0);

    /// <summary>Flattened polygon vertices, one count per polygon and explicit directed crossings.</summary>
    public static MeshContext FromPolygons(Vec3[] vertices, uint[] counts, Portal[] portals)
        => new(vertices, counts, portals, 1);

    public void Dispose() => handle.Dispose();

    public bool ProjectPoint(Vec3 p, float horizontal, float vertical, out uint node, out Vec3 point)
    {
        var s = MeshNative.ls_mesh_project(handle, p, horizontal, vertical, out node, out point);
        s.ThrowIfNot(Status.Ok, Status.NoPath, "mesh_project");
        return s == Status.Ok;
    }

    public bool LocatePoint(Vec3 p, out uint node) => ProjectPoint(p, 0.00001f, 0.00001f, out node, out _);

    public Vec3 NodePosition(uint id)
    {
        MeshNative.ls_mesh_center(handle, id, out var point).ThrowIfError("mesh_center");
        return point;
    }

    public void SetBlocked(uint node, bool blocked, uint to = uint.MaxValue)
        => MeshNative.ls_mesh_set_blocked(handle, node, to, (byte)(blocked ? 1 : 0)).ThrowIfError("mesh_block");

    public Path? FindPath(Vec3 start, Vec3 goal)
        => LocatePoint(start, out var a) && LocatePoint(goal, out var b) ? FindPathToNodes(a, new[] { b }) : null;

    public Path? FindPathToNodes(uint start, uint[] goals)
    {
        var s = MeshNative.ls_mesh_find(handle, start, goals, (UIntPtr)goals.Length, out var path);
        using (path)
        {
            if (s == Status.NoPath) return null;
            s.ThrowIfError("mesh_find");
            var nodes = new uint[(int)(ulong)Native.ls_path_len(path)];
            Native.ls_path_nodes(path, nodes, (UIntPtr)nodes.Length, out _).ThrowIfError("mesh_nodes");
            Native.ls_path_links(path, null, UIntPtr.Zero, out var count).ThrowIfNot(Status.Ok, Status.BufferTooSmall, "mesh_links");
            var links = new PathLink[(int)(ulong)count];
            Native.ls_path_links(path, links, count, out _).ThrowIfError("mesh_links");
            return new Path(nodes, links, Array.Empty<PathSegment>(), Native.ls_path_cost(path));
        }
    }

    public bool Raycast(uint start, uint end, Vec3 a, Vec3 b)
    {
        MeshNative.ls_mesh_raycast(handle, start, end, a, b, out var clear).ThrowIfError("mesh_raycast");
        return clear != 0;
    }

    public Vec3[] Funnel(Path path, Vec3 start, Vec3 end)
    {
        var n = (UIntPtr)path.Nodes.Length;
        MeshNative.ls_mesh_funnel(handle, path.Nodes, n, start, end, null, UIntPtr.Zero, out var count)
            .ThrowIfNot(Status.Ok, Status.BufferTooSmall, "mesh_funnel");
        var points = new Vec3[(int)(ulong)count];
        MeshNative.ls_mesh_funnel(handle, path.Nodes, n, start, end, points, count, out _).ThrowIfError("mesh_funnel");
        return points;
    }

    public uint[] ProjectBounds(Bounds bounds)
    {
        MeshNative.ls_mesh_project_bounds(handle, bounds, null, UIntPtr.Zero, out var count)
            .ThrowIfNot(Status.Ok, Status.BufferTooSmall, "mesh_bounds");
        var nodes = new uint[(int)(ulong)count];
        MeshNative.ls_mesh_project_bounds(handle, bounds, nodes, count, out _).ThrowIfError("mesh_bounds");
        return nodes;
    }

    public bool[] ReachableNodes(uint start)
    {
        MeshNative.ls_mesh_reachable(handle, start, null, UIntPtr.Zero, out var count)
            .ThrowIfNot(Status.Ok, Status.BufferTooSmall, "mesh_reachable");
        var mask = new byte[(int)(ulong)count];
        MeshNative.ls_mesh_reachable(handle, start, mask, count, out _).ThrowIfError("mesh_reachable");
        return Array.ConvertAll(mask, b => b != 0);
    }
}
