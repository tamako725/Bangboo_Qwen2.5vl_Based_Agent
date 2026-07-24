"""
B.11用户库管理小工具：列出/删除已注册用户。

背景：UserLibrary.remove_user()这个"人工删除出口"在user_library.py里早就实现了
(合规/隐私需要，随时可调用)，但一直没有一个方便用户直接调用的入口——之前只能自己
写一段Python代码手动构造UserLibrary().remove_user(user_id)，且user_id是内部生成
的"user_xxxxxxxx"这种十六进制串，用户实际认得的是屏幕上显示的"known01"这种标签，
两者对不上号，用起来很别扭。这个脚本把这两件事都补上。

用法：
    python manage_user_library.py                  # 列出所有已注册用户(默认动作)
    python manage_user_library.py --list           # 同上，显式指定
    python manage_user_library.py --remove known01 # 删除known01这个用户(接受known标签)
    python manage_user_library.py --remove user_cf282baa  # 也接受原始user_id
    python manage_user_library.py --remove known01 --yes  # 跳过确认提示，直接删除

删除操作会连同用户的照片文件一起删掉(user_library.UserLibrary.remove_user()内部
处理)，且是不可逆的——脚本默认会要求二次确认，除非传了--yes。

注意：这里显式传enabled=True构造UserLibrary，不依赖user_library.FACE_ID_ENABLED
这个运行时开关——即使主程序里B.11被临时关闭了，这个管理工具仍然应该能正常读写
index.json，不能因为运行时开关关了就连管理入口也一起失效。
"""

import argparse
import sys
import time

import user_library


def format_timestamp(ts):
    if ts is None:
        return "未知"
    try:
        return time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(ts))
    except (ValueError, OSError, OverflowError):
        return f"(无法解析: {ts})"


def format_duration(seconds):
    """把累计互动秒数格式化成人类可读的字符串，比如'3小时25分钟'。"""
    seconds = max(0.0, seconds)
    total_minutes = int(seconds // 60)
    hours, minutes = divmod(total_minutes, 60)
    if hours > 0:
        return f"{hours}小时{minutes}分钟"
    if minutes > 0:
        return f"{minutes}分钟"
    return f"{int(seconds)}秒"


def resolve_user_id(lib, target):
    """
    target可以是"known01"这种展示标签，也可以是原始user_id(比如"user_cf282baa")。
    返回匹配到的user_id；找不到时返回None。
    """
    if target in lib.users:
        return target

    target_lower = target.strip().lower()
    if target_lower.startswith("known"):
        try:
            slot = int(target_lower[len("known"):])
        except ValueError:
            return None
        for user_id, record in lib.users.items():
            if record.get("slot") == slot:
                return user_id

    return None


def list_users(lib):
    if lib.size() == 0:
        print("用户库当前是空的(0个已注册用户)。")
        return

    print(f"共{lib.size()}个已注册用户 ({lib.size()}/{user_library.MAX_LIBRARY_SIZE}):")
    # 按slot编号排序显示，比按user_id/字典插入顺序更符合直觉(known01排在known02前面)
    sorted_ids = sorted(
        lib.users.keys(),
        key=lambda uid: lib.users[uid].get("slot", 999),
    )
    for user_id in sorted_ids:
        record = lib.users[user_id]
        label = lib.display_label(user_id) or "(无标签)"
        created = format_timestamp(record.get("created_at"))
        last_interaction = format_timestamp(record.get("last_interaction_at"))
        num_embeddings = len(record.get("embeddings", []))
        photo_path = record.get("photo_path") or "(无照片)"
        friendliness = record.get("friendliness_score", user_library.FRIENDLINESS_BASELINE)
        friendliness_tier = user_library.friendliness_tier_name(friendliness)
        familiarity = lib.familiarity_coefficient(user_id)
        familiarity_tier = user_library.familiarity_tier_name(familiarity)
        cumulative_seconds = record.get("cumulative_interaction_seconds", 0.0)
        print(f"  {label:<10} user_id={user_id}  创建于{created}  "
              f"最后互动于{last_interaction}  样本数={num_embeddings}  照片={photo_path}")
        print(f"             友好度={friendliness:.2f}[{friendliness_tier}](1-5，3为中立)  "
              f"熟悉度系数={familiarity:.2f}[{familiarity_tier}](1.0-1.5)  "
              f"累计互动时长={format_duration(cumulative_seconds)}")


def remove_user(lib, target, skip_confirm):
    user_id = resolve_user_id(lib, target)
    if user_id is None:
        print(f"没找到匹配'{target}'的用户(接受known01这类标签，或者原始user_id)。"
              f"用 --list 看看当前库里都有谁。")
        return False

    label = lib.display_label(user_id) or "(无标签)"
    if not skip_confirm:
        answer = input(f"确定要删除 {label} (user_id={user_id}) 吗？这个操作不可逆，"
                        f"照片文件也会一起删掉。输入yes确认: ")
        if answer.strip().lower() != "yes":
            print("已取消，没有做任何改动。")
            return False

    removed = lib.remove_user(user_id)
    if removed:
        print(f"已删除 {label} (user_id={user_id})。")
    else:
        # 正常不会走到这里(resolve_user_id已经确认存在)，防御性处理
        print(f"删除失败：{user_id}不在库里(可能刚被并发修改过)。")
    return removed


def main():
    parser = argparse.ArgumentParser(description="B.11用户库管理小工具：列出/删除已注册用户")
    parser.add_argument("--list", action="store_true", help="列出所有已注册用户(默认动作)")
    parser.add_argument("--remove", metavar="TARGET",
                         help="删除指定用户，TARGET可以是known01这类标签，也可以是原始user_id")
    parser.add_argument("--yes", "-y", action="store_true",
                         help="删除时跳过二次确认提示(配合--remove使用，谨慎使用)")
    args = parser.parse_args()

    lib = user_library.UserLibrary(enabled=True)

    did_something = False
    if args.remove:
        remove_user(lib, args.remove, args.yes)
        did_something = True

    if args.list or not did_something:
        list_users(lib)


if __name__ == "__main__":
    main()
