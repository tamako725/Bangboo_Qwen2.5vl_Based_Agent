"""
测试脚本：验证 user_library.py 的 UserLibrary(20人库/匹配/LRU淘汰/持久化) 和
EnrollmentTracker("连续30s主用户 + 期间进过M2"才够格注册) 逻辑(assert式，失败会抛异常)。

user_library.py只依赖cv2/numpy(不依赖mediapipe/deepface/ultralytics)，不需要
像test_primary_user_tracker.py那样对重依赖打桩，可以直接import。
"""

import json
import os
import shutil
import tempfile

import numpy as np

import user_library
from user_library import UserLibrary, EnrollmentTracker


def make_embedding(seed, dim=8):
    rng = np.random.RandomState(seed)
    v = rng.normal(size=dim)
    return v.tolist()


def near(embedding, noise_scale=0.01, seed=0):
    rng = np.random.RandomState(seed)
    v = np.asarray(embedding) + rng.normal(scale=noise_scale, size=len(embedding))
    return v.tolist()


tmp_dir = tempfile.mkdtemp(prefix="bombu_user_library_test_")
index_path = os.path.join(tmp_dir, "index.json")
photos_dir = os.path.join(tmp_dir, "photos")

try:
    print("=" * 60)
    print("测试1：FACE_ID_ENABLED=False(或enabled=False) 时全部操作短路成空操作")
    print("=" * 60)
    lib_disabled = UserLibrary(enabled=False, index_path=index_path, photos_dir=photos_dir)
    emb = make_embedding(1)
    user_id = lib_disabled.enroll(emb, None, now=100.0)
    assert user_id is None, "测试1失败：禁用状态下enroll不应该真的注册"
    assert lib_disabled.size() == 0, "测试1失败：禁用状态下库应该保持为空"
    matched, distance = lib_disabled.match(emb)
    assert matched is None and distance is None, "测试1失败：禁用状态下match应该直接返回(None, None)"
    assert not os.path.exists(index_path), "测试1失败：禁用状态下不应该产生任何文件IO"
    print("测试1通过：禁用状态下UserLibrary完全不产生副作用")

    print()
    print("=" * 60)
    print("测试2：注册一个用户后，相近的embedding能匹配上，差异很大的embedding匹配不上")
    print("=" * 60)
    lib = UserLibrary(enabled=True, index_path=index_path, photos_dir=photos_dir)
    base_emb = make_embedding(42)
    user_id = lib.enroll(base_emb, None, now=100.0)
    assert user_id is not None, "测试2失败：启用状态下enroll应该成功注册"
    assert lib.size() == 1, "测试2失败：库内应该有1个用户"

    close_emb = near(base_emb, noise_scale=0.01, seed=1)
    matched_id, dist = lib.match(close_emb)
    assert matched_id == user_id, f"测试2失败：相近的embedding应该匹配上同一个用户，实际匹配到{matched_id}(distance={dist})"

    far_emb = make_embedding(9999)
    matched_id2, dist2 = lib.match(far_emb)
    assert matched_id2 is None, f"测试2失败：差异很大的embedding不应该匹配上任何用户(distance={dist2})"
    print(f"测试2通过：近距离匹配成功(distance={dist:.4f})，远距离正确拒绝(distance={dist2:.4f})")

    print()
    print("=" * 60)
    print("测试3：持久化 —— 重新构造UserLibrary指向同一个路径，能读回刚才注册的用户")
    print("=" * 60)
    lib_reloaded = UserLibrary(enabled=True, index_path=index_path, photos_dir=photos_dir)
    assert lib_reloaded.size() == 1, "测试3失败：重新加载后应该能看到之前注册的用户"
    matched_id3, _ = lib_reloaded.match(close_emb)
    assert matched_id3 == user_id, "测试3失败：重新加载后应该还能匹配上同一个用户"
    print("测试3通过：索引文件持久化/重新加载正常")

    print()
    print("=" * 60)
    print("测试4：LRU淘汰 —— 库满20人后再注册一个，应该淘汰last_interaction_at最久远的那个")
    print("=" * 60)
    lib4 = UserLibrary(enabled=True,
                        index_path=os.path.join(tmp_dir, "index4.json"),
                        photos_dir=os.path.join(tmp_dir, "photos4"))
    user_ids = []
    for i in range(user_library.MAX_LIBRARY_SIZE):
        uid = lib4.enroll(make_embedding(i), None, now=float(i))  # now依次递增，i=0最久远
        user_ids.append(uid)
    assert lib4.size() == user_library.MAX_LIBRARY_SIZE, "测试4失败：应该刚好装满20人"

    oldest_user_id = user_ids[0]  # now=0.0，最久远
    newcomer_id = lib4.enroll(make_embedding(999), None, now=1000.0)
    assert lib4.size() == user_library.MAX_LIBRARY_SIZE, "测试4失败：淘汰后库内人数应该还是20"
    assert oldest_user_id not in lib4.users, "测试4失败：应该淘汰last_interaction_at最久远的用户"
    assert newcomer_id in lib4.users, "测试4失败：新用户应该注册成功"
    print(f"测试4通过：淘汰了最久远的{oldest_user_id}，新用户{newcomer_id}注册成功")

    print()
    print("=" * 60)
    print("测试5：touch()更新last_interaction_at后，该用户不再是最久远的，不会被优先淘汰")
    print("=" * 60)
    # 找一个此刻仍在库里、非newcomer的用户，把它touch成最新，验证淘汰顺序随之改变
    survivor_id = user_ids[1]
    assert survivor_id in lib4.users, "前置条件：user_ids[1]这时应该还在库里"
    lib4.touch(survivor_id, now=2000.0)
    another_id = lib4.enroll(make_embedding(1000), None, now=1001.0)  # 库又满了，触发一次淘汰
    # 这次应该淘汰"此刻last_interaction_at最小"的那个，而不是刚被touch成2000.0的survivor_id
    assert survivor_id in lib4.users, "测试5失败：touch过的用户不应该被优先淘汰"
    print(f"测试5通过：touch()正确影响了LRU淘汰顺序，{survivor_id}被保留")

    print()
    print("=" * 60)
    print("测试6：EnrollmentTracker —— 30s主用户但从没进过M2，不应该触发注册")
    print("=" * 60)
    tracker = EnrollmentTracker()
    now = 5000.0
    tracker.update(identity_version=1, primary_user_detected=True, m_channel="M1", now=now)
    now += user_library.ENROLLMENT_MIN_PRIMARY_SECONDS + 1.0
    tracker.update(identity_version=1, primary_user_detected=True, m_channel="M1", now=now)
    assert tracker.should_attempt_enrollment(now) is False, "测试6失败：从没进过M2不应该够格注册"
    print("测试6通过：满30s但没进过M2，正确拒绝注册")

    print()
    print("=" * 60)
    print("测试7：EnrollmentTracker —— 30s主用户 + 期间进过M2 -> 够格注册；同session不重复触发")
    print("=" * 60)
    tracker2 = EnrollmentTracker()
    now2 = 6000.0
    tracker2.update(identity_version=2, primary_user_detected=True, m_channel="M1", now=now2)
    now2 += 5.0
    tracker2.update(identity_version=2, primary_user_detected=True, m_channel="M2", now=now2)  # 期间进过一次M2
    now2 += 5.0
    tracker2.update(identity_version=2, primary_user_detected=True, m_channel="M1", now=now2)  # M2结束，回到M1
    assert tracker2.should_attempt_enrollment(now2) is False, "测试7失败：还没满30s，不应该够格"

    now2 = 6000.0 + user_library.ENROLLMENT_MIN_PRIMARY_SECONDS + 1.0
    tracker2.update(identity_version=2, primary_user_detected=True, m_channel="M1", now=now2)
    assert tracker2.should_attempt_enrollment(now2) is True, "测试7失败：满30s且期间进过M2，应该够格注册"

    tracker2.mark_decided()
    assert tracker2.should_attempt_enrollment(now2 + 1.0) is False, "测试7失败：同一session标记决定后不应该重复触发"
    print("测试7通过：30s+M2门槛判定正确，且同session不重复触发")

    print()
    print("=" * 60)
    print("测试8：EnrollmentTracker —— identity_version变化(换了个人)应该重新计时")
    print("=" * 60)
    tracker3 = EnrollmentTracker()
    now3 = 7000.0
    tracker3.update(identity_version=3, primary_user_detected=True, m_channel="M2", now=now3)
    now3 += user_library.ENROLLMENT_MIN_PRIMARY_SECONDS + 1.0
    # 换了新的人(identity_version=4)，即使M_channel还是M2，也不应该沿用旧计时
    tracker3.update(identity_version=4, primary_user_detected=True, m_channel="M2", now=now3)
    assert tracker3.should_attempt_enrollment(now3) is False, "测试8失败：换人后应该重新计时，不能立刻够格"
    print("测试8通过：identity_version变化后正确重新计时")

    print()
    print("=" * 60)
    print("测试9：EnrollmentTracker —— 主用户丢失(primary_user_detected=False)应该清空计时")
    print("=" * 60)
    tracker4 = EnrollmentTracker()
    now4 = 8000.0
    tracker4.update(identity_version=5, primary_user_detected=True, m_channel="M2", now=now4)
    now4 += 5.0
    tracker4.update(identity_version=5, primary_user_detected=False, m_channel="M4", now=now4)  # 人走丢了
    now4 += user_library.ENROLLMENT_MIN_PRIMARY_SECONDS + 1.0
    # 同一个identity_version(实际场景中丢失后identity_version大多会变，这里刻意保持不变
    # 也要验证一旦detected=False过，之前攒的时长/M2记录不能继续累积)
    tracker4.update(identity_version=5, primary_user_detected=True, m_channel="M1", now=now4)
    assert tracker4.should_attempt_enrollment(now4) is False, "测试9失败：中途丢失过，计时应该被清空重来"
    print("测试9通过：主用户中途丢失会清空之前攒的时长/M2记录")

    print()
    print("=" * 60)
    print("测试10：remove_user() 人工删除出口")
    print("=" * 60)
    lib5 = UserLibrary(enabled=True,
                        index_path=os.path.join(tmp_dir, "index5.json"),
                        photos_dir=os.path.join(tmp_dir, "photos5"))
    uid5 = lib5.enroll(make_embedding(5), None, now=1.0)
    assert lib5.remove_user(uid5) is True, "测试10失败：删除已存在用户应该返回True"
    assert lib5.size() == 0, "测试10失败：删除后库应该为空"
    assert lib5.remove_user(uid5) is False, "测试10失败：删除不存在的用户应该返回False"
    print("测试10通过：remove_user()人工删除出口工作正常")

    print()
    print("=" * 60)
    print("测试11：display_label() 按注册顺序分配known01~known20，淘汰后槽位被下一个新用户复用")
    print("=" * 60)
    lib6 = UserLibrary(enabled=True,
                        index_path=os.path.join(tmp_dir, "index6.json"),
                        photos_dir=os.path.join(tmp_dir, "photos6"))
    ids6 = [lib6.enroll(make_embedding(200 + i), None, now=float(i)) for i in range(3)]
    assert lib6.display_label(ids6[0]) == "known01", "测试11失败：第1个注册的用户应该是known01"
    assert lib6.display_label(ids6[1]) == "known02", "测试11失败：第2个注册的用户应该是known02"
    assert lib6.display_label(ids6[2]) == "known03", "测试11失败：第3个注册的用户应该是known03"

    lib6.remove_user(ids6[1])  # 手动删除known02，模拟槽位被腾出来(淘汰同理会腾出槽位)
    new_id6 = lib6.enroll(make_embedding(999), None, now=100.0)
    assert lib6.display_label(new_id6) == "known02", (
        "测试11失败：空出来的known02应该被下一个新用户复用，而不是继续往后排到known04"
    )
    print("测试11通过：known标签按注册顺序分配，淘汰/删除后正确复用空出的编号")

    print()
    print("=" * 60)
    print("测试12：懒迁移 —— 旧版index.json没有slot字段时，按created_at顺序自动补上")
    print("=" * 60)
    legacy_index_path = os.path.join(tmp_dir, "legacy_index.json")
    legacy_photos_dir = os.path.join(tmp_dir, "legacy_photos")
    os.makedirs(legacy_photos_dir, exist_ok=True)
    legacy_payload = {
        "users": {
            "user_old_b": {"embeddings": [make_embedding(1)], "created_at": 20.0,
                            "last_interaction_at": 20.0, "photo_path": None},
            "user_old_a": {"embeddings": [make_embedding(2)], "created_at": 10.0,
                            "last_interaction_at": 10.0, "photo_path": None},
        }
    }
    with open(legacy_index_path, "w") as f:
        json.dump(legacy_payload, f)

    lib7 = UserLibrary(enabled=True, index_path=legacy_index_path, photos_dir=legacy_photos_dir)
    assert lib7.display_label("user_old_a") == "known01", (
        "测试12失败：created_at更早(10.0)的旧用户应该分到known01"
    )
    assert lib7.display_label("user_old_b") == "known02", (
        "测试12失败：created_at更晚(20.0)的旧用户应该分到known02"
    )
    print("测试12通过：旧版index.json加载时按created_at顺序自动补上了slot")

    print()
    print("=" * 60)
    print("测试13(B.12)：apply_friendliness_event() —— 未知事件key被忽略，已知key"
      "按'刺激-饱和'模型朝ceiling收敛(有diminishing returns，不会无限拉分)")
    print("=" * 60)
    lib8 = UserLibrary(enabled=True,
                        index_path=os.path.join(tmp_dir, "index8.json"),
                        photos_dir=os.path.join(tmp_dir, "photos8"))
    uid8 = lib8.enroll(make_embedding(8), None, now=1.0)
    assert lib8.users[uid8]["friendliness_score"] == user_library.FRIENDLINESS_BASELINE, (
        "测试13失败：新注册用户友好度应该从中立基准值开始"
    )

    lib8.apply_friendliness_event(uid8, "not_a_real_event_key")
    assert lib8.users[uid8]["friendliness_score"] == user_library.FRIENDLINESS_BASELINE, (
        "测试13失败：不认识的事件key不应该改变友好度分数"
    )

    ceiling = user_library.FRIENDLINESS_EVENT_CEILINGS["gesture:thumbs_up"]
    for _ in range(200):  # 反复触发很多次，验证确实收敛到ceiling附近而不是无限增长
        lib8.apply_friendliness_event(uid8, "gesture:thumbs_up")
    expected_score = user_library.FRIENDLINESS_BASELINE + ceiling
    assert abs(lib8.users[uid8]["friendliness_score"] - expected_score) < 1e-3, (
        f"测试13失败：反复触发同一事件应该收敛到baseline+ceiling={expected_score:.4f}附近，"
        f"实际={lib8.users[uid8]['friendliness_score']:.4f}(说明ceiling封顶没生效)"
    )
    print(f"测试13通过：未知key被忽略；反复刷gesture:thumbs_up收敛到"
          f"{lib8.users[uid8]['friendliness_score']:.4f}(baseline+ceiling={expected_score:.4f})，"
          f"没有无限增长")

    print()
    print("=" * 60)
    print("测试14(B.12)：friendliness_score最终会被clamp在[FRIENDLINESS_MIN, "
      "FRIENDLINESS_MAX]范围内，即使多种负面事件同时叠加触底")
    print("=" * 60)
    uid8b = lib8.enroll(make_embedding(80), None, now=2.0)
    negative_keys = [k for k, v in user_library.FRIENDLINESS_EVENT_CEILINGS.items() if v < 0]
    assert negative_keys, "前置条件：应该至少有一个负面事件key，不然这个测试没有意义"
    for _ in range(200):
        for key in negative_keys:
            lib8.apply_friendliness_event(uid8b, key)
    assert lib8.users[uid8b]["friendliness_score"] >= user_library.FRIENDLINESS_MIN, (
        "测试14失败：友好度分数不应该低于FRIENDLINESS_MIN"
    )
    assert lib8.users[uid8b]["friendliness_score"] <= user_library.FRIENDLINESS_MAX, (
        "测试14失败：友好度分数不应该超过FRIENDLINESS_MAX"
    )
    print(f"测试14通过：多种负面事件叠加后分数={lib8.users[uid8b]['friendliness_score']:.4f}，"
          f"正确被clamp在[{user_library.FRIENDLINESS_MIN}, {user_library.FRIENDLINESS_MAX}]内")

    print()
    print("=" * 60)
    print("测试15(B.12)：库禁用时apply_friendliness_event()/accumulate_interaction_time()"
      "应该完全短路，不产生任何改动")
    print("=" * 60)
    lib_disabled2 = UserLibrary(enabled=False, index_path=os.path.join(tmp_dir, "index_d2.json"),
                                 photos_dir=os.path.join(tmp_dir, "photos_d2"))
    lib_disabled2.apply_friendliness_event("some_uid", "gesture:thumbs_up")  # 不应该报错，也不应该有任何效果
    lib_disabled2.accumulate_interaction_time("some_uid", 100.0)
    assert lib_disabled2.users == {}, "测试15失败：禁用状态下不应该产生任何用户数据"
    print("测试15通过：库禁用时两个方法都正确短路，没有报错也没有副作用")

    print()
    print("=" * 60)
    print("测试16(B.12)：accumulate_interaction_time() —— dt<=0被忽略，正常dt正确累加"
      "且能持久化/重新加载")
    print("=" * 60)
    lib9 = UserLibrary(enabled=True,
                        index_path=os.path.join(tmp_dir, "index9.json"),
                        photos_dir=os.path.join(tmp_dir, "photos9"))
    uid9 = lib9.enroll(make_embedding(9), None, now=1.0)
    assert lib9.users[uid9]["cumulative_interaction_seconds"] == 0.0, (
        "测试16失败：新用户累计互动时长应该从0开始"
    )
    lib9.accumulate_interaction_time(uid9, 0.0)   # dt=0
    lib9.accumulate_interaction_time(uid9, -5.0)  # dt<0
    assert lib9.users[uid9]["cumulative_interaction_seconds"] == 0.0, (
        "测试16失败：dt<=0应该被忽略，不应该影响累计时长"
    )
    lib9.accumulate_interaction_time(uid9, 120.0)
    lib9.accumulate_interaction_time(uid9, 90.0)
    assert lib9.users[uid9]["cumulative_interaction_seconds"] == 210.0, (
        f"测试16失败：应该累加成210.0，实际{lib9.users[uid9]['cumulative_interaction_seconds']}"
    )
    lib9_reloaded = UserLibrary(enabled=True, index_path=os.path.join(tmp_dir, "index9.json"),
                                 photos_dir=os.path.join(tmp_dir, "photos9"))
    assert lib9_reloaded.users[uid9]["cumulative_interaction_seconds"] == 210.0, (
        "测试16失败：累计互动时长应该能持久化并重新加载"
    )
    print("测试16通过：dt<=0正确忽略，正常dt正确累加并能持久化")

    print()
    print("=" * 60)
    print("测试17(B.12)：familiarity_coefficient() —— 按累计互动秒数分档，边界值行为正确")
    print("=" * 60)
    assert user_library.familiarity_coefficient_from_seconds(0.0) == user_library.FAMILIARITY_BASE, (
        "测试17失败：0秒应该是基准熟悉度1.0"
    )
    assert user_library.familiarity_coefficient_from_seconds(299.9) == user_library.FAMILIARITY_BASE, (
        "测试17失败：不满5分钟应该还是基准熟悉度1.0"
    )
    assert user_library.familiarity_coefficient_from_seconds(300.0) == 1.1, (
        "测试17失败：恰好5分钟应该达到1.1"
    )
    assert user_library.familiarity_coefficient_from_seconds(900.0) == 1.2, "测试17失败：恰好15分钟应该达到1.2"
    assert user_library.familiarity_coefficient_from_seconds(3600.0) == 1.3, "测试17失败：恰好60分钟应该达到1.3"
    assert user_library.familiarity_coefficient_from_seconds(86400.0) == 1.4, "测试17失败：恰好24小时应该达到1.4"
    assert user_library.familiarity_coefficient_from_seconds(518400.0) == 1.5, "测试17失败：恰好144小时应该达到1.5"
    assert user_library.familiarity_coefficient_from_seconds(999999.0) == 1.5, (
        "测试17失败：超过144小时不应该继续增长，应该封顶在1.5"
    )

    lib10 = UserLibrary(enabled=True,
                         index_path=os.path.join(tmp_dir, "index10.json"),
                         photos_dir=os.path.join(tmp_dir, "photos10"))
    uid10 = lib10.enroll(make_embedding(10), None, now=1.0)
    assert lib10.familiarity_coefficient(uid10) == user_library.FAMILIARITY_BASE, (
        "测试17失败：刚注册的新用户熟悉度系数应该是基准值1.0"
    )
    lib10.accumulate_interaction_time(uid10, 1000.0)  # > 900(15分钟)
    assert lib10.familiarity_coefficient(uid10) == 1.2, "测试17失败：累计1000秒后应该是1.2"
    assert lib10.familiarity_coefficient("not_a_real_uid") == user_library.FAMILIARITY_BASE, (
        "测试17失败：不存在的用户应该返回基准熟悉度，而不是报错"
    )
    print("测试17通过：熟悉度系数各档位边界值正确，未知用户安全返回基准值")

    print()
    print("=" * 60)
    print("测试18(B.12)：懒迁移 —— 旧版index.json没有friendliness相关字段时，"
      "加载后自动补上中立默认值")
    print("=" * 60)
    legacy_index_path2 = os.path.join(tmp_dir, "legacy_index2.json")
    legacy_photos_dir2 = os.path.join(tmp_dir, "legacy_photos2")
    os.makedirs(legacy_photos_dir2, exist_ok=True)
    legacy_payload2 = {
        "users": {
            "user_old_c": {
                "embeddings": [make_embedding(3)], "created_at": 5.0,
                "last_interaction_at": 5.0, "photo_path": None, "slot": 1,
                # 故意不带friendliness_score/friendliness_categories/
                # cumulative_interaction_seconds这几个B.12新字段
            },
        }
    }
    with open(legacy_index_path2, "w") as f:
        json.dump(legacy_payload2, f)

    lib11 = UserLibrary(enabled=True, index_path=legacy_index_path2, photos_dir=legacy_photos_dir2)
    assert lib11.users["user_old_c"]["friendliness_score"] == user_library.FRIENDLINESS_BASELINE, (
        "测试18失败：缺字段的旧用户加载后应该补上中立基准分"
    )
    assert lib11.users["user_old_c"]["cumulative_interaction_seconds"] == 0.0, (
        "测试18失败：缺字段的旧用户加载后累计互动时长应该补0"
    )
    assert lib11.familiarity_coefficient("user_old_c") == user_library.FAMILIARITY_BASE, (
        "测试18失败：迁移后的旧用户熟悉度系数应该是基准值"
    )
    print("测试18通过：旧版index.json加载时正确补上了B.12的默认字段")

    print()
    print("=" * 60)
    print("测试19(B.12)：friendliness_tier_name() —— 分数落在正确的档位名称区间"
      "(边界值属于更高的那一档)")
    print("=" * 60)
    assert user_library.friendliness_tier_name(1.0) == "警戒信号", "测试19失败：1.0应该是警戒信号"
    assert user_library.friendliness_tier_name(1.99) == "警戒信号", "测试19失败：1.99应该还是警戒信号"
    assert user_library.friendliness_tier_name(2.0) == "微弱信号", "测试19失败：恰好2.0应该跳到微弱信号"
    assert user_library.friendliness_tier_name(2.99) == "微弱信号", "测试19失败：2.99应该还是微弱信号"
    assert user_library.friendliness_tier_name(3.0) == "清晰信号", "测试19失败：恰好3.0应该跳到清晰信号"
    assert user_library.friendliness_tier_name(3.99) == "清晰信号", "测试19失败：3.99应该还是清晰信号"
    assert user_library.friendliness_tier_name(4.0) == "共鸣频道", "测试19失败：恰好4.0应该跳到共鸣频道"
    assert user_library.friendliness_tier_name(5.0) == "共鸣频道", "测试19失败：5.0(满分)应该还是共鸣频道"
    print("测试19通过：4个友好度档位的边界(1.0/2.0/3.0/4.0/5.0)全部正确")

    print()
    print("=" * 60)
    print("测试20(B.12)：familiarity_tier_name() —— 6个离散熟悉度系数取值都能查到"
      "对应的档位名称，且能容忍浮点误差")
    print("=" * 60)
    expected_familiarity_names = {
        1.0: "访客权限", 1.1: "临时授权", 1.2: "常驻权限",
        1.3: "信任节点", 1.4: "核心节点", 1.5: "最高权限",
    }
    for coeff, expected_name in expected_familiarity_names.items():
        assert user_library.familiarity_tier_name(coeff) == expected_name, (
            f"测试20失败：熟悉度系数{coeff}应该对应'{expected_name}'，"
            f"实际='{user_library.familiarity_tier_name(coeff)}'"
        )
    # 浮点误差容忍：比如0.1+0.1+0.1这类运算可能得到1.2999999999999998而不是精确的1.3
    assert user_library.familiarity_tier_name(1.2999999999999998) == "信任节点", (
        "测试20失败：familiarity_tier_name()应该能容忍浮点误差，四舍五入后正确匹配"
    )
    assert user_library.familiarity_tier_name(9.9) == "未知", (
        "测试20失败：不在6个已知取值里的系数应该安全返回'未知'，而不是报错/返回None"
    )
    print("测试20通过：6个熟悉度档位名称全部正确，且能容忍浮点误差、未知值安全兜底")

    print()
    print("=" * 60)
    print("全部user_library测试通过")
    print("=" * 60)
finally:
    shutil.rmtree(tmp_dir, ignore_errors=True)
