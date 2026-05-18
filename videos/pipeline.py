"""阶段二: 视频下载 (纯下载, 多机多进程并行)

启动时自动从各机同步 dl_progress + invalid_ids, 确保不重复下载。
下载完成后单独运行 VLM 筛选。

用法:
  python3 pipeline.py --dl-workers 15 --total-shards 3 --shard-id 0
"""
import argparse
import json
import os
import random
import time
import threading
import urllib.request
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed

import yt_dlp

import importlib.util
_HERE = Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location("vconfig", _HERE / "config.py")
config = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(config)

logger = config.get_logger(__name__, "pipeline.log")

# === 路径 ===
DATA_DIR = Path("/srv/ontology/datas/videos")
FILTERED = DATA_DIR / "filtered.jsonl"
VIDEOS_DIR = DATA_DIR / "videos"
DL_PROGRESS = DATA_DIR / "dl_progress.txt"
INVALID_FILE = DATA_DIR / "invalid_ids.txt"
DISK_LIMIT_GB = 500

# === 所有机器地址 (HTTP 文件服务) ===
PEERS = [
    "http://node.example.invalid:8555/datas/videos",
    "http://node.example.invalid:8555/datas/videos",
    "http://node.example.invalid:8555/datas/videos",
]

# === 代理池 ===
PROXY_POOL = [
    "http://proxy.example.invalid:8128",
    "http://node.example.invalid:8128",
    "http://node.example.invalid:3128",
    "http://proxy.example.invalid:8188",
    "http://proxy.example.invalid:8891",
]
MAX_PER_PROXY = 3  # 每代理最大并发
_proxy_cooldown = {}
_proxy_semaphores = {p: threading.Semaphore(MAX_PER_PROXY) for p in PROXY_POOL}
_proxy_lock = threading.Lock()


# ==================== 跨机同步 ====================

def sync_from_peers():
    """从所有机器拉取 dl_progress 和 invalid_ids, 合并到本地"""
    all_done = set()
    all_invalid = set()

    for peer in PEERS:
        for fname, target in [("dl_progress.txt", all_done), ("invalid_ids.txt", all_invalid)]:
            try:
                url = f"{peer}/{fname}"
                data = urllib.request.urlopen(url, timeout=10).read().decode()
                ids = {l.strip() for l in data.splitlines() if l.strip()}
                target |= ids
            except Exception:
                pass

    # 合并本地
    local_done = config.read_lines(DL_PROGRESS)
    local_invalid = config.read_lines(INVALID_FILE)
    merged_done = local_done | all_done
    merged_invalid = local_invalid | all_invalid

    # 写回
    with open(DL_PROGRESS, "w") as f:
        f.write("\n".join(sorted(merged_done)) + "\n")
    with open(INVALID_FILE, "w") as f:
        f.write("\n".join(sorted(merged_invalid)) + "\n")

    logger.info(f"[同步] 本地:{len(local_done)} + 远程 → 合并:{len(merged_done)} done, {len(merged_invalid)} invalid")
    return merged_done, merged_invalid


# ==================== 代理管理 ====================

def _pick_proxy(vid):
    """选健康且有余量的代理"""
    now = time.time()
    with _proxy_lock:
        alive = [p for p in PROXY_POOL if _proxy_cooldown.get(p, 0) < now]
    if not alive:
        alive = PROXY_POOL
    # 按 hash 选, 但如果该代理信号量满则轮到下一个
    idx = hash(vid) % len(alive)
    for _ in range(len(alive)):
        p = alive[idx % len(alive)]
        if _proxy_semaphores[p].acquire(blocking=False):
            return p
        idx += 1
    # 全满则阻塞等第一个可用的
    p = alive[hash(vid) % len(alive)]
    _proxy_semaphores[p].acquire()
    return p


def _release_proxy(proxy):
    """释放代理并发槽"""
    _proxy_semaphores[proxy].release()


def _mark_bot(proxy):
    """冷却 15 分钟"""
    with _proxy_lock:
        _proxy_cooldown[proxy] = time.time() + 900
    logger.warning(f"[代理] {proxy.split('//')[1]} 被封, 冷却15min")


# ==================== 下载 ====================

def download_one(item, out_dir):
    """下载单个视频"""
    vid = item["video_id"]
    existing = [f for f in out_dir.glob(f"{vid}.*") if f.suffix in ('.mp4', '.webm', '.mkv')]
    if existing:
        return True, False

    proxy = _pick_proxy(vid)
    opts = {
        "proxy": proxy, "quiet": True, "no_warnings": True,
        "retries": 1, "socket_timeout": 30,
        "format": "best[height<=720]/best",
        "outtmpl": str(out_dir / f"{vid}.%(ext)s"),
    }
    try:
        with yt_dlp.YoutubeDL(opts) as ydl:
            ydl.download([f"https://www.youtube.com/watch?v={vid}"])
            if list(out_dir.glob(f"{vid}.*")):
                return True, False
            return False, False
    except Exception as e:
        if "bot" in str(e).lower() or "Sign in" in str(e):
            _mark_bot(proxy)
            return False, True
        return False, False
    finally:
        _release_proxy(proxy)


def run_download(workers, total_shards, shard_id):
    """主下载循环"""
    VIDEOS_DIR.mkdir(parents=True, exist_ok=True)

    # 启动时同步
    done, invalid = sync_from_peers()

    # 加载待下载列表并分片
    items = [json.loads(l) for l in open(FILTERED)]
    pending = [r for r in items
               if r["video_id"] not in done
               and r["video_id"] not in invalid
               and hash(r["video_id"]) % total_shards == shard_id]
    random.shuffle(pending)
    logger.info(f"[下载] 分片:{shard_id}/{total_shards} 待下:{len(pending)} workers:{workers}")

    if not pending:
        logger.info("[下载] 无待下载任务")
        return

    ok, fail = 0, 0
    BATCH = 100

    for batch_start in range(0, len(pending), BATCH):
        # 磁盘检查
        if disk_free_gb() < DISK_LIMIT_GB:
            logger.warning(f"[下载] 磁盘不足 {DISK_LIMIT_GB}GB, 停止")
            break

        # 全代理冷却时等待
        now = time.time()
        alive = [p for p in PROXY_POOL if _proxy_cooldown.get(p, 0) < now]
        if not alive:
            wait = min(_proxy_cooldown.values()) - now + 5
            logger.info(f"[下载] 全代理冷却, 等 {wait:.0f}s...")
            time.sleep(max(wait, 10))

        batch = pending[batch_start:batch_start + BATCH]
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futs = {pool.submit(download_one, item, VIDEOS_DIR): item for item in batch}
            for fut in as_completed(futs):
                item = futs[fut]
                success, _ = fut.result()
                if success:
                    config.append_line(DL_PROGRESS, item["video_id"])
                    ok += 1
                else:
                    fail += 1

        if (batch_start // BATCH) % 3 == 0:
            n_alive = sum(1 for p in PROXY_POOL if _proxy_cooldown.get(p, 0) < time.time())
            logger.info(f"[下载] [{batch_start+len(batch)}/{len(pending)}] "
                        f"成功:{ok} 失败:{fail} 代理:{n_alive}/{len(PROXY_POOL)} "
                        f"磁盘:{disk_free_gb():.0f}GB")

    logger.info(f"[下载] 完成! 成功:{ok} 失败:{fail}")


def disk_free_gb():
    st = os.statvfs(str(DATA_DIR))
    return st.f_bavail * st.f_frsize / (1024**3)


# ==================== 入口 ====================

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dl-workers", type=int, default=15)
    parser.add_argument("--total-shards", type=int, default=1)
    parser.add_argument("--shard-id", type=int, default=0)
    args = parser.parse_args()

    config.init_dirs()
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    run_download(args.dl_workers, args.total_shards, args.shard_id)
