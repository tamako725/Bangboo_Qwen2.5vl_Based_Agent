import assert from 'node:assert/strict';
import { readFile } from 'node:fs/promises';

const source = await readFile(new URL('../src/motion/FaceTimeline.js', import.meta.url), 'utf8');
const timeline = await import(`data:text/javascript;base64,${Buffer.from(source).toString('base64')}`);
const displaySource = await readFile(new URL('../src/motion/FaceDisplay.js', import.meta.url), 'utf8');
const viewerSource = await readFile(new URL('../src/main.js', import.meta.url), 'utf8');
const mapping = JSON.parse(await readFile(new URL('../../assets/emotion/index.json', import.meta.url), 'utf8'));

timeline.configureExpressionMapping(mapping);
const configured = timeline.expressionMapping();

assert.equal(mapping.schema_version, 1);
assert.equal(mapping.display.atomic_frame_fps, 2, '独立表情必须以 2 FPS 停留');
assert.equal(mapping.display.bvh_expression_fps, 2, 'BVH 表情必须以 2 FPS 推进');
assert.equal(mapping.mapping_authority.includes('唯一权威'), true);
assert.match(viewerSource, /configureExpressionMapping\(config\.expression_mapping\)/);
assert.doesNotMatch(viewerSource, /faceTargetLine|face-target-line/);

// 参数化图元已完全移除；显示应直接把 PNG 绘制进屏幕 Canvas。
assert.doesNotMatch(source, /FACE_PRIMITIVES|ellipseRing|ellipseArc|chevron/);
assert.doesNotMatch(displaySource, /drawEye|drawPrimitive|FACE_PRIMITIVES/);
assert.match(displaySource, /context\.drawImage\(image/);
assert.equal(timeline.FACE_ATOMIC_FRAMES.normal_00.imageUrl, '/bangboo-emotions/normal/frame_00.png');

for (const [name, frames] of Object.entries(configured.sequenceFrames)) {
    assert.ok(frames.length > 1, `${name} 必须是连续原帧段`);
    const [category, firstFrame] = frames[0].match(/^(.*)_(\d\d)$/).slice(1);
    for (const [offset, key] of frames.entries()) {
        const [, currentCategory, currentFrame] = key.match(/^(.*)_(\d\d)$/);
        assert.equal(currentCategory, category, `${name} 不可跨类别拼帧`);
        assert.equal(Number(currentFrame), Number(firstFrame) + offset, `${name} 原帧必须严格连续`);
    }
}

assert.equal(mapping.actions.length, 26, '交付文档的动作目录必须完整登记');
for (const action of mapping.actions) {
    const hasSchedule = Object.hasOwn(configured.actionSchedules, action.action_code);
    assert.ok(hasSchedule || action.status === 'document_has_no_screen_timeline', `${action.action_code} 未声明表情策略`);
}

const closed = timeline.frameFaceAt('M1U0I1E0', { phase: 'single', frame_count: 142, fps: 24, frame: 33 });
assert.equal(closed?.key, 'sleepy_07');
assert.equal(closed?.frame.imageUrl, '/bangboo-emotions/sleepy/frame_07.png');
assert.equal(timeline.frameFaceAt('M1U0I1E0', { phase: 'single', frame_count: 142, fps: 24, frame: 11 })?.key, 'dizzy_00');
assert.equal(timeline.frameFaceAt('M1U0I1E0', { phase: 'single', frame_count: 142, fps: 24, frame: 12 })?.key, 'dizzy_01');
assert.equal(timeline.frameFaceAt('M2U0I1E1', { phase: 'loop', frame_count: 53, fps: 24, frame: 0 })?.key, 'happy_03');
assert.equal(timeline.frameFaceAt('M4U0I1E0', { phase: 'loop', frame_count: 178, fps: 24, frame: 0 })?.key, 'sleepy_07');
const halfAwakeStart = timeline.halfAwakeTransitionFaceAt('M4U0I1E0', {
    phase: 'to_half_awake', transition_progress: 0,
});
const halfAwakeEnd = timeline.halfAwakeTransitionFaceAt('M4U0I1E0', {
    phase: 'to_half_awake', transition_progress: 1,
});
assert.equal(halfAwakeStart?.source, 'half-awake-transition');
assert.equal(halfAwakeStart?.progress, 0);
assert.equal(halfAwakeEnd?.progress, 1);
assert.equal(timeline.halfAwakeTransitionFaceAt('M4U0I1E0', { phase: 'loop' }), null);
assert.equal(timeline.atomicFrameAt(timeline.timelineForAction('M4U0I0E0'), 0).key, 'sleepy_07');
assert.equal(timeline.atomicFrameAt(timeline.timelineForAction('M4U0I0E0'), 499).key, 'sleepy_07');
assert.equal(timeline.atomicFrameAt(timeline.timelineForAction('M4U0I0E0'), 500).key, 'sleepy_08');

console.log('emotion index authority checks passed');
