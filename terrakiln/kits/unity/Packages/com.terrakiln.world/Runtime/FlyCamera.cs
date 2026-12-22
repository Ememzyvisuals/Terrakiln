// Free camera: hold the right mouse button to look, W A S D to move, Q and E down and up,
// Shift for speed. Uses the old Input Manager, which every new project has switched on.
using UnityEngine;

namespace Terrakiln
{
    public class FlyCamera : MonoBehaviour
    {
        public float speed = 30f;
        public float sensitivity = 2.5f;
        float _yaw, _pitch;

        void Start()
        {
            var e = transform.eulerAngles;
            _yaw = e.y;
            _pitch = e.x;
        }

        void Update()
        {
            if (Input.GetMouseButton(1))
            {
                _yaw += Input.GetAxis("Mouse X") * sensitivity;
                _pitch = Mathf.Clamp(_pitch - Input.GetAxis("Mouse Y") * sensitivity, -89f, 89f);
                transform.rotation = Quaternion.Euler(_pitch, _yaw, 0);
            }
            var d = Vector3.zero;
            if (Input.GetKey(KeyCode.W)) d += transform.forward;
            if (Input.GetKey(KeyCode.S)) d -= transform.forward;
            if (Input.GetKey(KeyCode.D)) d += transform.right;
            if (Input.GetKey(KeyCode.A)) d -= transform.right;
            if (Input.GetKey(KeyCode.E)) d += Vector3.up;
            if (Input.GetKey(KeyCode.Q)) d -= Vector3.up;
            var s = speed * (Input.GetKey(KeyCode.LeftShift) ? 4f : 1f);
            transform.position += d.normalized * s * Time.deltaTime;
        }
    }
}
