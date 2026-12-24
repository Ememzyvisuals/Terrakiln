// Voiceover with the user's own PlotWeaver key. The key stays in this browser: it is sent only to
// the PlotWeaver address set here, and kept on the device only when the user ticks "Remember".
export interface VoiceSettings { baseUrl: string; apiKey: string; voice: string; language: string; remember: boolean }

const KEY = 'terrakiln.voice.v1';
export const LANGUAGES = [
  { value: 'pcm', label: 'Nigerian Pidgin' }, { value: 'yo', label: 'Yoruba' }, { value: 'ig', label: 'Igbo' },
  { value: 'ha', label: 'Hausa' }, { value: 'en', label: 'English (Nigerian)' },
];

export function loadVoice(): VoiceSettings {
  try {
    const s = JSON.parse(localStorage.getItem(KEY) || 'null');
    if (s) return { ...defaults(), ...s, remember: true };
  } catch { /* ignore */ }
  return defaults();
}
function defaults(): VoiceSettings { return { baseUrl: '', apiKey: '', voice: '', language: 'pcm', remember: false }; }

export function saveVoice(s: VoiceSettings) {
  if (s.remember) localStorage.setItem(KEY, JSON.stringify(s)); else localStorage.removeItem(KEY);
}

/** Text to speech through PlotWeaver. Returns decoded audio. */
export async function synthesize(s: VoiceSettings, text: string, ctx: BaseAudioContext): Promise<AudioBuffer> {
  if (!s.baseUrl || !s.apiKey) throw new Error('Add your PlotWeaver address and API key first.');
  const res = await fetch(s.baseUrl.replace(/\/+$/, '') + '/tts', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json', Authorization: `Bearer ${s.apiKey}`, 'X-API-Key': s.apiKey },
    body: JSON.stringify({ text, language: s.language, voice: s.voice || undefined, format: 'wav' }),
  });
  if (!res.ok) throw new Error(`PlotWeaver answered ${res.status}`);
  const type = res.headers.get('content-type') || '';
  let bytes: ArrayBuffer;
  if (type.includes('json')) {
    const j = await res.json();
    const b64 = j.audio || j.audio_base64 || j.data;
    if (!b64) throw new Error('PlotWeaver sent no audio');
    bytes = Uint8Array.from(atob(b64), (c) => c.charCodeAt(0)).buffer;
  } else bytes = await res.arrayBuffer();
  return ctx.decodeAudioData(bytes);
}
