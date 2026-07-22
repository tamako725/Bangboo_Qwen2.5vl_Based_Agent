// 表情时间线运行时。
//
// 唯一映射来源是 sim/assets/emotion/index.json：服务端通过 /api/config 下发该文件。
// 此模块不包含图元、路径或动作码到表情的推断，只把映射中的连续源帧解析为 PNG。

export const FACE_CANVAS = Object.freeze({ width: 640, height: 262 });

const CATEGORIES = Object.freeze(['normal', 'serious', 'happy', 'sad', 'sleepy', 'excited', 'dizzy']);
const SOURCE_FRAME_COUNT = 16;
const keyFor = (category, frame) => `${category}_${String(frame).padStart(2, '0')}`;
const frameFor = (category, frame) => Object.freeze({
    sourceCategory: category,
    sourceFrame: frame,
    imageUrl: `/bangboo-emotions/${category}/frame_${String(frame).padStart(2, '0')}.png`,
});

export const FACE_ATOMIC_FRAMES = Object.freeze(Object.fromEntries(
    CATEGORIES.flatMap((category) => Array.from({ length: SOURCE_FRAME_COUNT }, (_, frame) => [
        keyFor(category, frame), frameFor(category, frame),
    ])),
));

let runtimeMapping = null;

function framesFromDefinition(name, definition) {
    if (!definition || !CATEGORIES.includes(definition.category)) throw new Error(`表情序列 ${name} 的类别无效`);
    const start = Number(definition.start_frame);
    const end = Number(definition.end_frame);
    if (!Number.isInteger(start) || !Number.isInteger(end) || start < 0 || end >= SOURCE_FRAME_COUNT || end < start) {
        throw new Error(`表情序列 ${name} 的原帧区间无效`);
    }
    return Object.freeze(Array.from({ length: end - start + 1 }, (_, offset) => keyFor(definition.category, start + offset)));
}

function compilePhases(mapping, actionCode, actionDefinition) {
    const template = actionDefinition.template == null ? null : mapping.motion_templates?.[actionDefinition.template];
    if (actionDefinition.template != null && !template) throw new Error(`${actionCode} 引用了不存在的动作模板`);
    const source = template || actionDefinition;
    const phases = {};
    for (const phase of ['entry', 'loop', 'exit', 'single']) {
        const rawSegments = source[phase];
        if (rawSegments == null) continue;
        if (!Array.isArray(rawSegments) || rawSegments.length === 0) throw new Error(`${actionCode}/${phase} 没有帧段`);
        let previousEnd = -1;
        phases[phase] = Object.freeze(rawSegments.map((rawSegment) => {
            const [startFrame, endFrame, sequence] = rawSegment;
            if (!Number.isInteger(startFrame) || startFrame < 0 || (endFrame !== null && (!Number.isInteger(endFrame) || endFrame < startFrame))) {
                throw new Error(`${actionCode}/${phase} 的 BVH 帧区间无效`);
            }
            if (startFrame < previousEnd) throw new Error(`${actionCode}/${phase} 的 BVH 帧区间倒序`);
            previousEnd = endFrame ?? Number.POSITIVE_INFINITY;
            if (!mapping.sequenceFrames[sequence]) throw new Error(`${actionCode}/${phase} 引用了未知表情序列 ${sequence}`);
            return Object.freeze({ startFrame, endFrame: endFrame ?? Number.POSITIVE_INFINITY, sequence });
        }));
    }
    return Object.freeze({
        sourceFrameCount: actionDefinition.source_frame_count ?? null,
        phases: Object.freeze(phases),
    });
}

/** Configure all display policy and action mappings from emotion/index.json. */
export function configureExpressionMapping(mapping) {
    if (!mapping || mapping.schema_version !== 1 || !mapping.display || !mapping.sequence_definitions || !mapping.motion_mappings) {
        throw new Error('emotion/index.json 缺少表情映射字段');
    }
    const atomicFrameFps = Number(mapping.display.atomic_frame_fps);
    const bvhExpressionFps = Number(mapping.display.bvh_expression_fps);
    if (!(atomicFrameFps > 0) || !(bvhExpressionFps > 0)) throw new Error('emotion/index.json 的显示帧率无效');

    const sequenceFrames = Object.freeze(Object.fromEntries(Object.entries(mapping.sequence_definitions)
        .map(([name, definition]) => [name, framesFromDefinition(name, definition)])));
    const compiledForTemplates = { ...mapping, sequenceFrames };
    const actionSchedules = Object.freeze(Object.fromEntries(Object.entries(mapping.motion_mappings)
        .map(([code, definition]) => [code, compilePhases(compiledForTemplates, code, definition)])));
    const fallbackSequences = Object.freeze({ ...(mapping.fallback_sequences || {}) });
    const defaultFallback = mapping.display.fallback_sequence;
    if (!sequenceFrames[defaultFallback]) throw new Error('emotion/index.json 的默认回退序列不存在');
    for (const [code, sequence] of Object.entries(fallbackSequences)) {
        if (!sequenceFrames[sequence]) throw new Error(`${code} 的回退序列不存在`);
    }
    runtimeMapping = Object.freeze({
        atomicFrameFps,
        bvhExpressionFps,
        defaultFallback,
        fallbackSequences,
        sequenceFrames,
        actionSchedules,
        raw: mapping,
    });
    return runtimeMapping;
}

export function expressionMapping() {
    if (!runtimeMapping) throw new Error('尚未加载 emotion/index.json');
    return runtimeMapping;
}

export function timelineForAction(actionCode) {
    const mapping = expressionMapping();
    return mapping.sequenceFrames[mapping.fallbackSequences[actionCode] || mapping.defaultFallback];
}

export function frameFaceAt(actionCode, playbackContext) {
    const mapping = expressionMapping();
    const schedule = mapping.actionSchedules[actionCode]?.phases[playbackContext?.phase];
    if (!schedule || playbackContext?.frame == null) return null;
    const actionSchedule = mapping.actionSchedules[actionCode];
    if (actionSchedule.sourceFrameCount != null && playbackContext.frame_count !== actionSchedule.sourceFrameCount) return null;
    const bvhFrame = Math.floor(playbackContext.frame);
    const segment = schedule.find(({ startFrame, endFrame }) => bvhFrame >= startFrame && bvhFrame <= endFrame);
    if (!segment) return null;
    const frames = mapping.sequenceFrames[segment.sequence];
    const bvhFps = Number(playbackContext.fps) > 0 ? Number(playbackContext.fps) : mapping.bvhExpressionFps;
    const step = Math.floor((bvhFrame - segment.startFrame) * mapping.bvhExpressionFps / bvhFps);
    const key = frames[step % frames.length];
    return { key, frame: FACE_ATOMIC_FRAMES[key], bvhFrame, source: 'bvh-frame' };
}

/**
 * The five-second transition into M4U0I1E0 has no local BVH frame: the body
 * blends the previous motion toward half-awake.  Expose a continuous display
 * progress value so the face can close from round eyes without falling back to
 * the previous action's expression.
 */
export function halfAwakeTransitionFaceAt(actionCode, playbackContext) {
    if (actionCode !== 'M4U0I1E0' || playbackContext?.phase !== 'to_half_awake') return null;
    const progress = Math.min(Math.max(Number(playbackContext.transition_progress) || 0, 0), 1);
    return {
        key: `half-awake-transition-${Math.round(progress * 1000)}`,
        frame: FACE_ATOMIC_FRAMES.normal_00,
        progress,
        source: 'half-awake-transition',
    };
}

export function atomicFrameAt(timeline, elapsedMs) {
    const entries = timeline?.length ? timeline : timelineForAction();
    const durationMs = 1000 / expressionMapping().atomicFrameFps;
    const index = Math.floor(Math.max(0, elapsedMs) / durationMs) % entries.length;
    const key = entries[index];
    return { key, frame: FACE_ATOMIC_FRAMES[key], source: 'fallback' };
}

export function assertTransitionOrder(timeline, label = 'timeline') {
    for (const key of timeline) {
        if (!FACE_ATOMIC_FRAMES[key]) throw new Error(`${label}: 找不到 PNG 表情原帧 ${key}`);
    }
}
