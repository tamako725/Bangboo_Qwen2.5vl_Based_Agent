/** Materialise emotion/index.json into browseable action archive directories. */
import { cp, mkdir, readFile, writeFile } from 'node:fs/promises';
import { dirname, join, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';

const scriptDir = dirname(fileURLToPath(import.meta.url));
const viewerRoot = resolve(scriptDir, '..');
const repoRoot = resolve(viewerRoot, '..', '..');
const sourceRoot = join(repoRoot, 'sim', 'assets', 'emotion_frames');
const archiveRoot = join(repoRoot, 'sim', 'assets', 'emotion');
const index = JSON.parse(await readFile(join(archiveRoot, 'index.json'), 'utf8'));

if (!index.mapping_authority || !index.sequence_definitions || !index.motion_mappings) {
    throw new Error('emotion/index.json 不是可归档的权威映射');
}
const frameKeys = (sequence) => {
    const definition = index.sequence_definitions[sequence];
    if (!definition) throw new Error(`未知表情序列: ${sequence}`);
    return Array.from({ length: definition.end_frame - definition.start_frame + 1 }, (_, offset) => {
        const frame = definition.start_frame + offset;
        return `${definition.category}_${String(frame).padStart(2, '0')}`;
    });
};
const frameSource = (key) => {
    const [, category, frame] = key.match(/^(.*)_(\d\d)$/) || [];
    if (!category) throw new Error(`无效原帧 key: ${key}`);
    return { category, frame: Number(frame), key };
};
const phasesFor = (code) => {
    const action = index.motion_mappings[code];
    if (!action) return {};
    const definition = action.template ? index.motion_templates?.[action.template] : action;
    if (!definition) throw new Error(`${code} 引用了未知动作模板`);
    return Object.fromEntries(['entry', 'loop', 'exit', 'single'].flatMap((phase) => {
        const segments = definition[phase];
        if (!segments) return [];
        return [[phase, segments.map(([start, end, sequence]) => ({
            local_bvh_frames: [start, end], source_sequence: sequence,
            source_frames: frameKeys(sequence), playback: 'loop',
        }))]];
    }));
};

for (const action of index.actions) {
    const directory = join(archiveRoot, action.directory);
    const phases = phasesFor(action.action_code);
    const uniqueFrames = new Map();
    for (const segments of Object.values(phases)) {
        for (const segment of segments) for (const key of segment.source_frames) uniqueFrames.set(key, frameSource(key));
    }
    await mkdir(join(directory, 'source_frames'), { recursive: true });
    const sourceFrames = [];
    for (const item of [...uniqueFrames.values()].sort((a, b) => a.key.localeCompare(b.key))) {
        const file = `${item.key}.png`;
        await cp(join(sourceRoot, item.category, `frame_${String(item.frame).padStart(2, '0')}.png`), join(directory, 'source_frames', file), { force: true });
        sourceFrames.push({ ...item, file: `source_frames/${file}` });
    }
    await writeFile(join(directory, 'expression_mapping.json'), `${JSON.stringify({
        schema_version: 2,
        authority: '../index.json', action_code: action.action_code, action_directory: action.directory,
        status: action.status, display: index.display, phases, source_frames: sourceFrames,
    }, null, 2)}\n`, 'utf8');
}

console.log(`已依据 emotion/index.json 归档 ${index.actions.length} 个动作`);
