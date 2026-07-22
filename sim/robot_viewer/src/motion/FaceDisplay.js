import * as THREE from 'three';
import {
    FACE_ATOMIC_FRAMES,
    FACE_CANVAS,
    atomicFrameAt,
    frameFaceAt,
    halfAwakeTransitionFaceAt,
    timelineForAction,
} from './FaceTimeline.js';

const FACE_SCREEN_WIDTH = 0.148;
// 物理屏幕和 Canvas 必须使用同一宽高比，避免图元在三维屏上再次拉伸。
const FACE_SCREEN_HEIGHT = FACE_SCREEN_WIDTH * FACE_CANVAS.height / FACE_CANVAS.width;
const FACE_SCREEN_CENTER = [0.085, 0.0, 0.050 - FACE_SCREEN_WIDTH / 2 + 0.060];
const FACE_SCREEN_Y_ROTATION = THREE.MathUtils.degToRad(-25);

/** A procedural, atomic-frame display rigidly parented to the URDF yaw_link. */
export class FaceDisplay {
    constructor(model) {
        this.model = model;
        this.activeAction = null;
        this.actionStartedAt = performance.now();
        this.lastFrameKey = null;
        this.currentFrame = null;
        this.imageCache = new Map();
        this.canvas = document.createElement('canvas');
        this.canvas.width = FACE_CANVAS.width;
        this.canvas.height = FACE_CANVAS.height;
        this.context = this.canvas.getContext('2d');
        this.texture = new THREE.CanvasTexture(this.canvas);
        this.texture.colorSpace = THREE.SRGBColorSpace;
        this.texture.minFilter = THREE.LinearFilter;
        this.texture.magFilter = THREE.LinearFilter;
        this.material = null;
        this.mount = null;
    }

    async attach() {
        const yawLink = this.model.getLink?.('yaw_link')?.threeObject || this.model.links?.yaw_link;
        if (!yawLink) throw new Error('未找到 yaw_link，无法挂载面部屏幕');

        this.mount = new THREE.Group();
        this.mount.name = 'BangbooFaceDisplay';
        this.mount.position.set(...FACE_SCREEN_CENTER);
        this.mount.rotation.y = FACE_SCREEN_Y_ROTATION;
        yawLink.add(this.mount);

        const bezel = new THREE.Mesh(
            new THREE.BoxGeometry(0.006, FACE_SCREEN_WIDTH + 0.012, FACE_SCREEN_HEIGHT + 0.012),
            new THREE.MeshStandardMaterial({ color: 0x030303, roughness: 0.35 }),
        );
        this.mount.add(bezel);

        const geometry = new THREE.BufferGeometry();
        const halfWidth = FACE_SCREEN_WIDTH / 2;
        const halfHeight = FACE_SCREEN_HEIGHT / 2;
        geometry.setAttribute('position', new THREE.Float32BufferAttribute([
            0.0035, -halfWidth, -halfHeight,
            0.0035, halfWidth, -halfHeight,
            0.0035, halfWidth, halfHeight,
            0.0035, -halfWidth, halfHeight,
        ], 3));
        geometry.setAttribute('uv', new THREE.Float32BufferAttribute([
            0, 0, 1, 0, 1, 1, 0, 1,
        ], 2));
        geometry.setIndex([0, 1, 2, 0, 2, 3]);
        geometry.computeVertexNormals();
        this.material = new THREE.MeshStandardMaterial({
            color: 0xffffff,
            emissive: 0xffffff,
            emissiveIntensity: 1.0,
            roughness: 0.45,
            side: THREE.DoubleSide,
            toneMapped: false,
        });
        this.mount.add(new THREE.Mesh(geometry, this.material));
        this.drawFrame(FACE_ATOMIC_FRAMES.normal_00);
    }

    update(actionCode, playbackContext) {
        if (!this.material) return null;
        if (actionCode !== this.activeAction) {
            this.activeAction = actionCode;
            this.actionStartedAt = performance.now();
            this.lastFrameKey = null;
        }
        const frame = halfAwakeTransitionFaceAt(actionCode, playbackContext)
            || frameFaceAt(actionCode, playbackContext)
            || atomicFrameAt(timelineForAction(actionCode), performance.now() - this.actionStartedAt);
        this.currentFrame = frame;
        if (frame.key !== this.lastFrameKey) {
            this.lastFrameKey = frame.key;
            if (frame.source === 'half-awake-transition') this.drawHalfAwakeTransition(frame);
            else this.drawFrame(frame.frame);
        }
        return frame;
    }

    drawHalfAwakeTransition(frame) {
        const normal = this.imageFor(FACE_ATOMIC_FRAMES.normal_00.imageUrl);
        const sleepBar = this.imageFor(FACE_ATOMIC_FRAMES.sleepy_07.imageUrl);
        const draw = () => {
            if (this.currentFrame?.key !== frame.key || !normal.complete || normal.naturalWidth <= 0) return;
            const progress = frame.progress;
            const close = Math.min(progress / 0.86, 1.0);
            const easedClose = close * close * (3.0 - 2.0 * close);
            const verticalScale = 1.0 - 0.56 * easedClose;
            const lineMix = Math.min(Math.max((progress - 0.86) / 0.14, 0.0), 1.0);
            const easedLineMix = lineMix * lineMix * (3.0 - 2.0 * lineMix);
            const context = this.context;
            context.fillStyle = '#000000';
            context.fillRect(0, 0, this.canvas.width, this.canvas.height);
            context.save();
            context.translate(0, this.canvas.height * (1.0 - verticalScale) / 2.0);
            context.scale(1.0, verticalScale);
            context.drawImage(normal, 0, 0, this.canvas.width, this.canvas.height);
            context.restore();
            if (easedLineMix > 0.0 && sleepBar.complete && sleepBar.naturalWidth > 0) {
                context.globalAlpha = easedLineMix;
                context.drawImage(sleepBar, 0, 0, this.canvas.width, this.canvas.height);
                context.globalAlpha = 1.0;
            }
            this.texture.needsUpdate = true;
            this.material.map = this.texture;
            this.material.emissiveMap = this.texture;
            this.material.needsUpdate = true;
        };
        if (normal.complete && normal.naturalWidth > 0) draw();
        else normal.addEventListener('load', draw, { once: true });
        if (sleepBar.complete && sleepBar.naturalWidth > 0) draw();
        else sleepBar.addEventListener('load', draw, { once: true });
    }

    drawFrame(frame) {
        if (!frame?.imageUrl) return;
        const image = this.imageFor(frame.imageUrl);
        const draw = () => {
            // draw 回调可能晚于下一帧图片到达；只允许当前帧覆盖屏幕。
            if (this.currentFrame?.frame?.imageUrl && this.currentFrame.frame.imageUrl !== frame.imageUrl) return;
            const context = this.context;
            context.fillStyle = '#000000';
            context.fillRect(0, 0, this.canvas.width, this.canvas.height);
            context.drawImage(image, 0, 0, this.canvas.width, this.canvas.height);
            this.texture.needsUpdate = true;
            this.material.map = this.texture;
            this.material.emissiveMap = this.texture;
            this.material.needsUpdate = true;
        };
        if (image.complete && image.naturalWidth > 0) draw();
        else image.addEventListener('load', draw, { once: true });
    }

    imageFor(url) {
        let image = this.imageCache.get(url);
        if (!image) {
            image = new Image();
            image.decoding = 'async';
            image.src = url;
            this.imageCache.set(url, image);
        }
        return image;
    }

}
