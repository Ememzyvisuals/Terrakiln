// Streams a Terrakiln place into the scene.
//
// Every chunk comes in four levels of detail: lod0 full, lod1 simple, lod2 plain, lod3 blocks.
// lod1 to lod3 stand everywhere from the start under one LODGroup that cross-fades between them
// by screen size. Full-detail chunks (lod0) load as the viewer comes near, join the LODGroup as
// its first level and unload behind it. Props are loaded once per model and copied, with GPU
// instancing on their materials; the shared window parts (kind win_part), which come in tens of
// thousands, are drawn straight from matrices with Graphics.RenderMeshInstanced. Full-detail
// chunks get mesh colliders.
//
// Every position in area.json is in glTF metres. axes.glb has corners 1, 2 and 3 m along glTF X, Y
// and Z: the world reads back where glTFast put them and turns every placement the same way, so
// the props always line up with the chunk meshes whatever the importer's axis rule.
using System;
using System.Collections.Generic;
using System.Threading.Tasks;
using GLTFast;
using UnityEngine;
using UnityEngine.Networking;

namespace Terrakiln
{
    [Serializable] public class AreaIndex { public string[] areas; }
    [Serializable] public class Model { public string file; public string kind; }

    [Serializable]
    public class Placement
    {
        public int m;
        public float[] p;
        public float[] q;
        public float[] s;
        public bool far;
        public bool moving;
    }

    [Serializable]
    public class Chunk
    {
        public string id;
        public float[] bounds;
        public float[] centre;
        public string lod0;
        public string lod1;
        public string lod2;
        public string lod3;
        public Placement[] props;
    }

    [Serializable]
    public class Area
    {
        public string format;
        public string slug;
        public string axes;
        public Model[] models;
        public Chunk[] chunks;
        public string traffic;
    }

    public class TerrakilnWorld : MonoBehaviour
    {
        [Tooltip("Folder under StreamingAssets/Terrakiln. Empty: the newest place in areas.json.")]
        public string area = "";
        [Tooltip("What decides which chunks load (the main camera if empty).")]
        public Transform viewer;
        public float nearRadius = 380f;
        public float propRadius = 320f;
        public float farPropRadius = 1400f;
        public bool collisions = true;
        public bool startOverArea = true;
        [Tooltip("Screen height (share of the screen) below which each level gives way to the next: lod0, lod1, lod2, lod3.")]
        public float[] lodScreenHeights = { 0.45f, 0.18f, 0.07f, 0.004f };

        public Area Meta { get; private set; }
        public string AreaUrl { get; private set; }
        public bool Ready { get; private set; }
        /// <summary>glTF axes to Unity axes, with the importer's scale.</summary>
        public Matrix4x4 Axes { get; private set; } = Matrix4x4.identity;
        public GameObject[] Templates { get; private set; }

        Matrix4x4 _rot = Matrix4x4.identity;

        class ChunkState
        {
            public Chunk data;
            public Transform root;
            public Vector3 centre;
            public GameObject far, near;
            public LODGroup lods;
            public readonly List<Renderer[]> farLevels = new List<Renderer[]>();
            public readonly List<Batch> windows = new List<Batch>();
            public bool windowsOn;
            public GltfImport nearImport;
            public bool loading;
            public readonly List<GameObject> nearProps = new List<GameObject>();
            public readonly List<GameObject> farProps = new List<GameObject>();
        }

        class Batch
        {
            public Mesh mesh;
            public Material[] mats;
            public readonly List<Matrix4x4> list = new List<Matrix4x4>();
            public Matrix4x4[] m;
        }

        readonly List<ChunkState> _chunks = new List<ChunkState>();
        float _tick;

        public static string Root => Application.streamingAssetsPath + "/Terrakiln";

        async void Start()
        {
            if (viewer == null && Camera.main != null) viewer = Camera.main.transform;
            if (string.IsNullOrEmpty(area))
            {
                var idx = JsonUtility.FromJson<AreaIndex>(await ReadText(Root + "/areas.json") ?? "{}");
                if (idx?.areas == null || idx.areas.Length == 0)
                {
                    Debug.LogError("Terrakiln: no place in StreamingAssets/Terrakiln. Run `terrakiln kit <slug> unity --out <this project>`.");
                    return;
                }
                area = idx.areas[0];
            }
            AreaUrl = Root + "/" + area;
            var text = await ReadText(AreaUrl + "/area.json");
            if (text == null) { Debug.LogError("Terrakiln: " + AreaUrl + "/area.json is missing"); return; }
            Meta = JsonUtility.FromJson<Area>(text);
            await MeasureAxes();

            var holder = new GameObject("Terrakiln prop models");
            holder.SetActive(false);
            holder.transform.SetParent(transform, false);
            Templates = new GameObject[Meta.models.Length];
            for (int i = 0; i < Meta.models.Length; i++)
            {
                var g = new GltfImport();
                if (!await g.Load(Url(Meta.models[i].file))) continue;
                var t = new GameObject(Meta.models[i].file);
                t.transform.SetParent(holder.transform, false);
                await g.InstantiateMainSceneAsync(t.transform);
                foreach (var r in t.GetComponentsInChildren<Renderer>(true))
                    foreach (var mat in r.sharedMaterials)
                        if (mat != null) mat.enableInstancing = true;
                Templates[i] = t;
            }

            foreach (var c in Meta.chunks)
            {
                var root = new GameObject(c.id).transform;
                root.SetParent(transform, false);
                var st = new ChunkState { data = c, root = root, centre = ToUnity(c.centre) };
                st.far = new GameObject("far");
                st.far.transform.SetParent(root, false);
                foreach (var file in new[] { c.lod1, c.lod2, c.lod3 })
                {
                    if (string.IsNullOrEmpty(file)) break;
                    var g = new GltfImport();
                    if (!await g.Load(Url(file))) break;
                    var lv = new GameObject(System.IO.Path.GetFileNameWithoutExtension(file));
                    lv.transform.SetParent(st.far.transform, false);
                    await g.InstantiateMainSceneAsync(lv.transform);
                    st.farLevels.Add(lv.GetComponentsInChildren<Renderer>());
                }
                st.lods = st.far.AddComponent<LODGroup>();
                st.lods.fadeMode = LODFadeMode.CrossFade;
                st.lods.animateCrossFading = true;
                SetLods(st, null);
                var batches = new Dictionary<int, Batch>();
                foreach (var pl in c.props)
                {
                    if (pl.moving) continue;   // cars, buses and trains TerrakilnTraffic drives
                    if (pl.m < 0 || pl.m >= Templates.Length || Templates[pl.m] == null) continue;
                    if (Meta.models[pl.m].kind == "win_part")
                    {
                        if (!batches.TryGetValue(pl.m, out var b))
                        {
                            var mf = Templates[pl.m].GetComponentInChildren<MeshFilter>(true);
                            var mr = mf ? mf.GetComponent<MeshRenderer>() : null;
                            if (mf == null || mr == null) continue;
                            b = batches[pl.m] = new Batch { mesh = mf.sharedMesh, mats = mr.sharedMaterials };
                            b.list.Add(Templates[pl.m].transform.worldToLocalMatrix * mf.transform.localToWorldMatrix);
                        }
                        b.list.Add(PlaceMatrix(pl) * b.list[0]);
                        continue;
                    }
                    var go = Instantiate(Templates[pl.m], root);
                    Place(go.transform, pl);
                    go.SetActive(false);
                    (pl.far ? st.farProps : st.nearProps).Add(go);
                }
                foreach (var b in batches.Values)
                {
                    b.m = b.list.GetRange(1, b.list.Count - 1).ToArray();
                    b.list.Clear();
                    st.windows.Add(b);
                }
                _chunks.Add(st);
            }
            if (startOverArea && viewer != null && _chunks.Count > 0)
            {
                var mid = Vector3.zero;
                foreach (var ch in _chunks) mid += ch.centre;
                mid /= _chunks.Count;
                viewer.position = mid + new Vector3(0, 90, -160);
                viewer.LookAt(mid);
            }
            Ready = true;
            Debug.Log($"Terrakiln: {area}, {_chunks.Count} chunks, {Meta.models.Length} prop models");
        }

        void Update()
        {
            if (!Ready || viewer == null) return;
            _tick -= Time.deltaTime;
            if (_tick > 0) return;
            _tick = 0.25f;
            var p = viewer.position;
            foreach (var ch in _chunks)
            {
                var d = new Vector2(p.x - ch.centre.x, p.z - ch.centre.z).magnitude;
                if (d < nearRadius && ch.near == null && !ch.loading && !string.IsNullOrEmpty(ch.data.lod0))
                    _ = LoadNear(ch);
                else if (d > nearRadius * 1.25f && ch.near != null)
                {
                    Destroy(ch.near);
                    ch.nearImport?.Dispose();
                    ch.near = null;
                    ch.nearImport = null;
                    SetLods(ch, null);
                }
                ch.windowsOn = d < propRadius;
                foreach (var g in ch.nearProps) g.SetActive(d < propRadius);
                foreach (var g in ch.farProps) g.SetActive(d < farPropRadius);
            }
        }

        async Task LoadNear(ChunkState ch)
        {
            ch.loading = true;
            var g = new GltfImport();
            if (await g.Load(Url(ch.data.lod0)))
            {
                var go = new GameObject("lod0");
                go.transform.SetParent(ch.far != null ? ch.far.transform : ch.root, false);   // under the LODGroup
                await g.InstantiateMainSceneAsync(go.transform);
                ch.near = go;
                ch.nearImport = g;
                if (collisions)
                    foreach (var mf in go.GetComponentsInChildren<MeshFilter>())
                        mf.gameObject.AddComponent<MeshCollider>().sharedMesh = mf.sharedMesh;
                SetLods(ch, go.GetComponentsInChildren<Renderer>());
            }
            ch.loading = false;
        }

        /// <summary>The chunk's LODGroup: lod0 first when it is loaded, then lod1 to lod3.</summary>
        void SetLods(ChunkState ch, Renderer[] near)
        {
            if (ch.lods == null) return;
            var levels = new List<Renderer[]>();
            if (near != null) levels.Add(near);
            levels.AddRange(ch.farLevels);
            var lods = new LOD[levels.Count];
            int first = near != null ? 0 : 1;   // without lod0, lod1 takes the nearest screen sizes too
            for (int i = 0; i < levels.Count; i++)
            {
                int k = Mathf.Min(first + i, lodScreenHeights.Length - 1);
                lods[i] = new LOD(i == levels.Count - 1 ? lodScreenHeights[lodScreenHeights.Length - 1] : lodScreenHeights[k], levels[i]);
                lods[i].fadeTransitionWidth = 0.25f;
            }
            ch.lods.SetLODs(lods);
            ch.lods.RecalculateBounds();
        }

        void LateUpdate()
        {
            // the shared window parts of every near chunk, drawn as GPU instances
            foreach (var ch in _chunks)
            {
                if (!ch.windowsOn) continue;
                foreach (var b in ch.windows)
                    for (int s = 0; s < b.mesh.subMeshCount && s < b.mats.Length; s++)
                    {
                        if (b.mats[s] == null) continue;
                        var rp = new RenderParams(b.mats[s]) { shadowCastingMode = UnityEngine.Rendering.ShadowCastingMode.On, receiveShadows = true };
                        for (int i = 0; i < b.m.Length; i += 1023)
                            Graphics.RenderMeshInstanced(rp, b.mesh, s, b.m, Mathf.Min(1023, b.m.Length - i), i);
                    }
            }
        }

        Matrix4x4 PlaceMatrix(Placement pl) =>
            Matrix4x4.TRS(ToUnity(pl.p), ToUnity(new Quaternion(pl.q[0], pl.q[1], pl.q[2], pl.q[3])), ScaleOf(pl));

        /// <summary>A glTF-metres point from area.json or traffic.json in Unity space.</summary>
        public Vector3 ToUnity(float[] v) => Axes.MultiplyPoint3x4(new Vector3(v[0], v[1], v[2]));

        /// <summary>A glTF rotation (x, y, z, w) in Unity space.</summary>
        public Quaternion ToUnity(Quaternion q)
        {
            var r = Matrix4x4.Rotate(q);
            return (_rot * r * _rot.transpose).rotation;
        }

        public void Place(Transform t, Placement pl)
        {
            t.position = ToUnity(pl.p);
            t.rotation = ToUnity(new Quaternion(pl.q[0], pl.q[1], pl.q[2], pl.q[3]));
            t.localScale = ScaleOf(pl);
        }

        Vector3 ScaleOf(Placement pl)
        {
            var s = pl.s != null && pl.s.Length == 3 ? new Vector3(pl.s[0], pl.s[1], pl.s[2]) : Vector3.one;
            return new Vector3(
                Mathf.Abs(_rot.m00) * s.x + Mathf.Abs(_rot.m01) * s.y + Mathf.Abs(_rot.m02) * s.z,
                Mathf.Abs(_rot.m10) * s.x + Mathf.Abs(_rot.m11) * s.y + Mathf.Abs(_rot.m12) * s.z,
                Mathf.Abs(_rot.m20) * s.x + Mathf.Abs(_rot.m21) * s.y + Mathf.Abs(_rot.m22) * s.z);
        }

        async Task MeasureAxes()
        {
            // glTFast's own rule (X flipped) if the probe cannot be read
            var a = Matrix4x4.Scale(new Vector3(-1, 1, 1));
            var g = new GltfImport();
            if (await g.Load(Url(string.IsNullOrEmpty(Meta.axes) ? "axes.glb" : Meta.axes)))
            {
                var probe = new GameObject("axes probe");
                await g.InstantiateMainSceneAsync(probe.transform);
                var mf = probe.GetComponentInChildren<MeshFilter>();
                if (mf != null && mf.sharedMesh != null && mf.sharedMesh.isReadable)
                {
                    var pts = new List<Vector3>();
                    foreach (var v in mf.sharedMesh.vertices)
                    {
                        var w = probe.transform.InverseTransformPoint(mf.transform.TransformPoint(v));
                        if (w.magnitude < 0.01f) continue;
                        // importers split vertices by normal: each corner comes several times
                        if (pts.Exists(q => (q - w).magnitude < 0.001f * Mathf.Max(1f, w.magnitude))) continue;
                        pts.Add(w);
                    }
                    pts.Sort((x, y) => x.magnitude.CompareTo(y.magnitude));
                    if (pts.Count >= 3)
                    {
                        a = Matrix4x4.identity;
                        a.SetColumn(0, pts[0] / 1f);
                        a.SetColumn(1, pts[1] / 2f);
                        a.SetColumn(2, pts[2] / 3f);
                        a.m33 = 1;
                    }
                }
                Destroy(probe);
                g.Dispose();
            }
            Axes = a;
            var r = Matrix4x4.identity;
            for (int c = 0; c < 3; c++)
            {
                Vector3 col = a.GetColumn(c);
                r.SetColumn(c, col.normalized);
            }
            _rot = r;
        }

        public string Url(string file) => AreaUrl + "/" + file;

        public static async Task<string> ReadText(string path)
        {
            var url = path.Contains("://") ? path : "file://" + path;
            using (var req = UnityWebRequest.Get(url))
            {
                var op = req.SendWebRequest();
                while (!op.isDone) await Task.Yield();
                return req.result == UnityWebRequest.Result.Success ? req.downloadHandler.text : null;
            }
        }
    }
}
