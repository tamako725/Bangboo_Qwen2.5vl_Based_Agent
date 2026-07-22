import * as THREE from 'three';
import { OrbitControls } from 'three/examples/jsm/controls/OrbitControls.js';
import URDFLoader from 'urdf-loader';
import { FaceDisplay } from './motion/FaceDisplay.js';
import { configureExpressionMapping } from './motion/FaceTimeline.js';

class BangbooViewer {
    constructor() {
        this.scene = new THREE.Scene();
        this.scene.background = new THREE.Color(0x111318);
        this.camera = new THREE.PerspectiveCamera(45, innerWidth / innerHeight, 0.01, 100);
        this.camera.position.set(0.55, 0.35, 0.55);
        this.renderer = new THREE.WebGLRenderer({ antialias: true });
        this.renderer.setPixelRatio(devicePixelRatio);
        this.renderer.setSize(innerWidth, innerHeight);
        this.renderer.shadowMap.enabled = true;
        this.renderer.shadowMap.type = THREE.PCFSoftShadowMap;
        document.body.append(this.renderer.domElement);
        this.controls = new OrbitControls(this.camera, this.renderer.domElement);
        this.controls.target.set(0, 0.08, 0);
        this.controls.enableDamping = true;
        this.robot = null;
        this.faceDisplay = null;
        this.faceTargetOverlay = null;
        this.paused = false;
        this.requestInFlight = false;
        this.inferenceInFlight = false;
        this.faceTargetRequest = Promise.resolve();
        this.elements = {
            source: document.querySelector('#source'), playing: document.querySelector('#playing'),
            detail: document.querySelector('#detail'), status: document.querySelector('#status'),
            select: document.querySelector('#action-select'), pause: document.querySelector('#pause'),
            qwenSpeech: document.querySelector('#qwen-speech'),
            qwenImage: document.querySelector('#qwen-image'),
            qwenPerson: document.querySelector('#qwen-person'),
            qwenSubmit: document.querySelector('#qwen-submit'),
            qwenResult: document.querySelector('#qwen-result'),
            qwenStatus: document.querySelector('#qwen-status'),
            faceX: document.querySelector('#face-x'),
            faceY: document.querySelector('#face-y'),
            faceZ: document.querySelector('#face-z'),
            faceNote: document.querySelector('#face-target-note'),
        };
        this.setupScene();
        this.setupControls();
        addEventListener('resize', () => this.resize());
    }

    setupScene() {
        this.grid = new THREE.GridHelper(1, 20, 0x576070, 0x303744);
        this.scene.add(this.grid);
        this.axes = new THREE.AxesHelper(0.16);
        this.axes.visible = false;
        this.scene.add(this.axes);
        this.ambient = new THREE.HemisphereLight(0xffffff, 0x333842, 2.2);
        this.scene.add(this.ambient);
        this.keyLight = new THREE.DirectionalLight(0xffffff, 2.6);
        this.keyLight.position.set(0.35, 0.7, 0.4);
        this.keyLight.castShadow = true;
        this.scene.add(this.keyLight);
        this.ground = new THREE.Mesh(new THREE.PlaneGeometry(2, 2), new THREE.ShadowMaterial({ opacity: 0.2 }));
        this.ground.rotation.x = -Math.PI / 2;
        this.ground.receiveShadow = true;
        this.scene.add(this.ground);
    }

    setupControls() {
        const toggle = (id, target) => {
            const button = document.querySelector(id);
            button.addEventListener('click', () => {
                target.visible = !target.visible;
                button.classList.toggle('active', target.visible);
                this.render();
            });
        };
        document.querySelector('#toggle-model').addEventListener('click', (event) => {
            if (!this.robot) return;
            this.robot.visible = !this.robot.visible;
            event.currentTarget.classList.toggle('active', this.robot.visible);
            this.render();
        });
        toggle('#toggle-axes', this.axes);
        toggle('#toggle-grid', this.grid);
        document.querySelector('#toggle-shadows').addEventListener('click', (event) => {
            this.renderer.shadowMap.enabled = !this.renderer.shadowMap.enabled;
            this.ground.visible = this.renderer.shadowMap.enabled;
            event.currentTarget.classList.toggle('active', this.renderer.shadowMap.enabled);
            this.render();
        });
        document.querySelector('#toggle-lights').addEventListener('click', (event) => {
            const enabled = this.ambient.intensity > 0;
            this.ambient.intensity = enabled ? 0 : 2.2;
            this.keyLight.intensity = enabled ? 0 : 2.6;
            event.currentTarget.classList.toggle('active', !enabled);
            this.render();
        });
        const panelButton = document.querySelector('#toggle-panel');
        const setPanelVisible = (visible) => {
            document.body.classList.toggle('motion-panel-hidden', !visible);
            panelButton.classList.toggle('active', visible);
            panelButton.textContent = visible ? '面板' : '显示面板';
            this.resize();
        };
        setPanelVisible(innerWidth >= 600);
        panelButton.addEventListener('click', () => {
            setPanelVisible(document.body.classList.contains('motion-panel-hidden'));
        });
        this.elements.select.addEventListener('change', () => this.setManualCode(this.elements.select.value || null));
        document.querySelector('#follow').addEventListener('click', () => this.setManualCode(null));
        document.querySelector('#apply-face-target').addEventListener('click', () => this.setManualFaceTarget());
        document.querySelector('#follow-face-target').addEventListener('click', () => this.setManualFaceTarget(null));
        addEventListener('keydown', (event) => this.handleFaceTargetKey(event));
        this.elements.pause.addEventListener('click', () => {
            this.paused = !this.paused;
            this.elements.pause.textContent = this.paused ? '继续显示' : '暂停显示';
            this.setStatus(this.paused ? '显示已暂停；动作源仍在运行。' : '实时回放中。');
            if (!this.paused) this.poll();
        });
        this.elements.qwenSubmit.addEventListener('click', () => this.runInference());
        this.elements.qwenSpeech.addEventListener('keydown', (event) => {
            if (event.key === 'Enter' && (event.ctrlKey || event.metaKey)) {
                event.preventDefault();
                this.runInference();
            }
        });
    }

    async start() {
        try {
            const config = await this.fetchJSON('/api/config');
            configureExpressionMapping(config.expression_mapping);
            if (!config.qwen?.enabled) {
                this.elements.qwenSubmit.disabled = true;
                this.setQwenStatus('查看器启动时未启用大模型桥。', true);
            } else {
                this.setQwenStatus(`模型服务：${config.qwen.url}`);
            }
            this.elements.select.replaceChildren(new Option('跟随决策 JSON', ''));
            config.codes.forEach((code) => this.elements.select.add(new Option(code, code)));
            await this.loadRobot();
            setInterval(() => this.poll(), 1000 / 60);
            this.animate();
            await this.poll();
        } catch (error) {
            this.setStatus(`启动失败：${error.message}`, true);
            console.error(error);
        }
    }

    loadRobot() {
        this.setStatus('正在加载邦布模型与表情屏…');
        return new Promise((resolve, reject) => {
            const loader = new URDFLoader();
            loader.load('/bangboo-assets/small_head_ear.urdf', async (robot) => {
                try {
                    robot.rotation.x = -Math.PI / 2;
                    robot.traverse((item) => { if (item.isMesh) { item.castShadow = true; item.receiveShadow = true; } });
                    this.robot = robot;
                    this.scene.add(robot);
                    this.createFaceTargetOverlay();
                    this.faceDisplay = new FaceDisplay(robot);
                    await this.faceDisplay.attach();
                    this.setStatus('已加载，等待运动轨迹。');
                    resolve();
                } catch (error) { reject(error); }
            }, undefined, reject);
        });
    }

    async poll() {
        if (this.paused || this.requestInFlight || !this.robot) return;
        this.requestInFlight = true;
        try {
            const state = await this.fetchJSON('/api/motion');
            state.joint_names.forEach((name, index) => this.robot.joints[name]?.setJointValue(state.targets[index]));
            const faceActionCode = state.phase === 'to_half_awake'
                ? state.target_code
                : state.active_code;
            const faceFrame = this.faceDisplay?.update(faceActionCode, state);
            this.elements.source.textContent = state.manual_code ? `手动：${state.requested_code}` : `决策：${state.source_code}`;
            this.elements.playing.textContent = `${state.active_code} · ${state.phase_cn}`;
            let faceDetail = null;
            if (faceFrame?.source === 'bvh-frame') {
                faceDetail = `表情同步 BVH 帧 ${faceFrame.bvhFrame}`;
            } else if (Number.isInteger(faceFrame?.frame.sourceFrame)) {
                faceDetail = `表情原帧 ${faceFrame.frame.sourceCategory}/frame_${String(faceFrame.frame.sourceFrame).padStart(2, '0')}`;
            } else if (faceFrame?.frame.role === 'transition') {
                faceDetail = `表情过渡 ${faceFrame.frame.transition} ${faceFrame.transitionStep}/${faceFrame.transitionLength}`;
            } else if (faceFrame) {
                faceDetail = `表情关键帧 ${faceFrame.key}`;
            }
            this.elements.detail.textContent = [
                state.kind_cn,
                state.frame == null ? null : `帧 ${Number(state.frame).toFixed(1)}`,
                faceDetail,
                state.attention?.mode ? `注视 ${state.attention.mode}` : null,
            ].filter(Boolean).join(' · ');
            this.elements.select.value = state.manual_code || '';
            this.syncFaceTarget(state);
            this.updateFaceTargetOverlay(state.face_target, Boolean(state.manual_face_target));
            this.setStatus('实时回放中。');
            this.render();
        } catch (error) {
            this.setStatus(`连接运动服务失败：${error.message}`, true);
        } finally { this.requestInFlight = false; }
    }

    async setManualCode(code) {
        try {
            await this.fetchJSON('/api/control', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ manual_code: code }) });
            await this.poll();
        } catch (error) { this.setStatus(`动作切换失败：${error.message}`, true); }
    }

    syncFaceTarget(state) {
        const target = state.face_target;
        if (!target) {
            this.elements.faceNote.textContent = '空间注视已关闭。';
            return;
        }
        const targetInputs = [this.elements.faceX, this.elements.faceY, this.elements.faceZ];
        if (!targetInputs.includes(document.activeElement)) {
            [this.elements.faceX.value, this.elements.faceY.value, this.elements.faceZ.value]
                = target.map((value) => Number(value).toFixed(2));
        }
        this.elements.faceNote.textContent = state.manual_face_target
            ? '手动注视覆盖中；点击“跟随决策”恢复 JSON 目标。'
            : '跟随决策 JSON；未提供目标时使用默认位置。';
    }

    createFaceTargetOverlay() {
        if (!this.robot || this.faceTargetOverlay) return;
        const overlay = new THREE.Group();
        overlay.name = 'BangbooFaceTarget';
        overlay.visible = false;
        const markerMaterial = new THREE.MeshBasicMaterial({
            color: 0x55eaff, depthTest: false, depthWrite: false,
        });
        const haloMaterial = new THREE.MeshBasicMaterial({
            color: 0x55eaff, transparent: true, opacity: 0.30,
            depthTest: false, depthWrite: false,
        });
        const marker = new THREE.Mesh(new THREE.SphereGeometry(0.028, 18, 12), markerMaterial);
        marker.name = 'face-target-point';
        const halo = new THREE.Mesh(new THREE.SphereGeometry(0.047, 18, 12), haloMaterial);
        halo.name = 'face-target-halo';
        overlay.add(halo, marker);
        this.robot.add(overlay);
        this.faceTargetOverlay = overlay;
    }

    updateFaceTargetOverlay(target, manual) {
        if (!this.faceTargetOverlay) return;
        if (!Array.isArray(target) || target.length !== 3) {
            this.faceTargetOverlay.visible = false;
            return;
        }
        this.faceTargetOverlay.visible = true;
        this.faceTargetOverlay.position.set(target[0], target[1], target[2]);
        const color = manual ? 0xffd45a : 0x55eaff;
        this.faceTargetOverlay.children.forEach((item) => item.material?.color?.setHex(color));
    }

    async setManualFaceTarget(target) {
        try {
            const faceTarget = target === null ? null : (
                Array.isArray(target) ? target : [
                    Number(this.elements.faceX.value),
                    Number(this.elements.faceY.value),
                    Number(this.elements.faceZ.value),
                ]
            );
            if (faceTarget && faceTarget.some((value) => !Number.isFinite(value))) {
                throw new Error('请填写有效的 X、Y、Z 坐标。');
            }
            this.faceTargetRequest = this.faceTargetRequest.catch(() => {}).then(async () => {
                await this.fetchJSON('/api/control', {
                    method: 'POST',
                    headers: { 'Content-Type': 'application/json' },
                    body: JSON.stringify({ face_target: faceTarget }),
                });
                await this.poll();
            });
            await this.faceTargetRequest;
        } catch (error) {
            this.setStatus(`人脸目标设置失败：${error.message}`, true);
        }
    }

    handleFaceTargetKey(event) {
        if (event.ctrlKey || event.metaKey || event.altKey
            || ['INPUT', 'SELECT', 'TEXTAREA'].includes(document.activeElement?.tagName)) return;
        const step = 0.05;
        const delta = {
            w: [step, 0, 0], s: [-step, 0, 0],
            a: [0, step, 0], d: [0, -step, 0],
            q: [0, 0, step], e: [0, 0, -step],
        }[event.key.toLowerCase()];
        if (!delta) return;
        event.preventDefault();
        const inputs = [this.elements.faceX, this.elements.faceY, this.elements.faceZ];
        const target = inputs.map((input, index) => {
            const value = (Number(input.value) || 0) + delta[index];
            return Math.min(Number(input.max), Math.max(Number(input.min), value));
        });
        [this.elements.faceX.value, this.elements.faceY.value, this.elements.faceZ.value]
            = target.map((value) => value.toFixed(2));
        this.setManualFaceTarget(target);
    }

    async runInference() {
        if (this.inferenceInFlight) return;
        const speechText = this.elements.qwenSpeech.value.trim();
        const imageFile = this.elements.qwenImage.files[0];
        if (!speechText && !imageFile) {
            this.setQwenStatus('请输入文字或选择一张场景图。', true);
            return;
        }
        this.inferenceInFlight = true;
        this.elements.qwenSubmit.disabled = true;
        this.elements.qwenSubmit.textContent = '推理中…';
        this.setQwenStatus('正在调用本地 Qwen3-VL…');
        try {
            const payload = {
                speech_text: speechText,
                speech_detected: Boolean(speechText),
                vision_context: {
                    camera_active: Boolean(imageFile),
                    person_detected: Boolean(imageFile && this.elements.qwenPerson.checked),
                    visual_mode: imageFile ? 'simulation_upload' : 'no_camera',
                },
            };
            if (imageFile) payload.image = await this.readAsDataURL(imageFile);
            const result = await this.fetchJSON('/api/inference', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify(payload),
            });
            const response = result.model_response;
            const decision = result.decision;
            this.elements.qwenResult.textContent = [
                `${decision.action_code} · ${decision.action_name}`,
                `E ${Number(decision.E).toFixed(1)} / U ${Number(decision.U).toFixed(1)} / I ${Number(decision.I).toFixed(1)}`,
                response.scene_cue ? `依据：${response.scene_cue}` : null,
            ].filter(Boolean).join(' · ');
            this.setQwenStatus(`推理完成，模型耗时 ${Number(response.timing?.perception_inference_ms || 0).toFixed(0)} ms。`);
            await this.poll();
        } catch (error) {
            this.setQwenStatus(`大模型驱动失败：${error.message}`, true);
        } finally {
            this.inferenceInFlight = false;
            this.elements.qwenSubmit.disabled = false;
            this.elements.qwenSubmit.textContent = '推理并驱动动作';
        }
    }

    readAsDataURL(file) {
        return new Promise((resolve, reject) => {
            const reader = new FileReader();
            reader.addEventListener('load', () => resolve(reader.result), { once: true });
            reader.addEventListener('error', () => reject(new Error('无法读取场景图')), { once: true });
            reader.readAsDataURL(file);
        });
    }

    async fetchJSON(url, options) {
        const response = await fetch(url, options);
        const payload = await response.json().catch(() => ({}));
        if (!response.ok) throw new Error(payload.error || `${response.status} ${response.statusText}`);
        return payload;
    }

    setStatus(text, error = false) { this.elements.status.textContent = text; this.elements.status.classList.toggle('error', error); }
    setQwenStatus(text, error = false) { this.elements.qwenStatus.textContent = text; this.elements.qwenStatus.classList.toggle('error', error); }
    resize() { this.camera.aspect = innerWidth / innerHeight; this.camera.updateProjectionMatrix(); this.renderer.setSize(innerWidth, innerHeight); this.render(); }
    animate() { requestAnimationFrame(() => this.animate()); this.controls.update(); this.renderer.render(this.scene, this.camera); }
    render() { this.renderer.render(this.scene, this.camera); }
}

new BangbooViewer().start();
