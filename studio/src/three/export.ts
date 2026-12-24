import * as THREE from 'three';
import { GLTFExporter } from 'three/addons/exporters/GLTFExporter.js';

export async function exportPlace(place: THREE.Object3D, extras: THREE.Object3D, name: string, binary: boolean, windows?: (() => THREE.Group) | null): Promise<Blob> {
  const root = new THREE.Group();
  root.name = name;
  for (const src of [place, extras]) for (const c of src.children) root.add(c.name === 'Windows' && windows && c.visible ? windows() : c.userData.full && c.visible ? c.userData.full(c) : c.clone());
  const out = await new GLTFExporter().parseAsync(root, { binary, onlyVisible: true, includeCustomExtensions: false });
  return binary
    ? new Blob([out as ArrayBuffer], { type: 'model/gltf-binary' })
    : new Blob([JSON.stringify(out)], { type: 'model/gltf+json' });
}

export function download(blob: Blob, filename: string) {
  const a = document.createElement('a');
  a.href = URL.createObjectURL(blob); a.download = filename;
  document.body.appendChild(a); a.click(); a.remove();
  setTimeout(() => URL.revokeObjectURL(a.href), 4000);
}
