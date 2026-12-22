// Open the project, press Play: if the open scene has no TerrakilnWorld yet, this adds one with a
// fly camera, a sun and (when the place has traffic) moving cars. Add your own TerrakilnWorld to a
// scene to set it up by hand instead.
using System.IO;
using UnityEngine;

namespace Terrakiln
{
    public static class TerrakilnBootstrap
    {
        [RuntimeInitializeOnLoadMethod(RuntimeInitializeLoadType.AfterSceneLoad)]
        static void AddWorld()
        {
            if (Object.FindFirstObjectByType<TerrakilnWorld>() != null) return;
            if (Application.platform != RuntimePlatform.Android && Application.platform != RuntimePlatform.WebGLPlayer
                && !File.Exists(TerrakilnWorld.Root + "/areas.json")) return;
            var cam = Camera.main;
            if (cam == null)
            {
                cam = new GameObject("Camera").AddComponent<Camera>();
                cam.tag = "MainCamera";
            }
            cam.farClipPlane = 5000f;
            if (cam.GetComponent<FlyCamera>() == null) cam.gameObject.AddComponent<FlyCamera>();
            if (Object.FindFirstObjectByType<Light>() == null)
            {
                var sun = new GameObject("Sun").AddComponent<Light>();
                sun.type = LightType.Directional;
                sun.intensity = 1.2f;
                sun.shadows = LightShadows.Soft;
                sun.transform.rotation = Quaternion.Euler(52f, -35f, 0f);
            }
            var go = new GameObject("Terrakiln");
            var world = go.AddComponent<TerrakilnWorld>();
            world.viewer = cam.transform;
            go.AddComponent<TerrakilnTraffic>();
        }
    }
}
