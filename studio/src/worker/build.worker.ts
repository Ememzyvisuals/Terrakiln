import { build, type BuildInput } from './build';

self.onmessage = (e: MessageEvent<BuildInput>) => {
  try {
    const out = build(e.data);
    const transfer: Transferable[] = [out.trees.buffer];
    for (const l of out.layers) transfer.push(l.mesh.positions.buffer, l.mesh.normals.buffer, l.mesh.colors.buffer, l.mesh.uvs.buffer);
    (self as unknown as Worker).postMessage({ ok: true, out }, transfer);
  } catch (err) {
    (self as unknown as Worker).postMessage({ ok: false, message: (err as Error).message });
  }
};
