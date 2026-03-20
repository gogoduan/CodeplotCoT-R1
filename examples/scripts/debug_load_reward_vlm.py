import argparse
import ctypes
import os
import platform
import traceback


def get_glibc_version() -> str:
    try:
        libc = ctypes.CDLL("libc.so.6")
        libc.gnu_get_libc_version.restype = ctypes.c_char_p
        return libc.gnu_get_libc_version().decode("utf-8")
    except Exception:
        return "unknown"


def try_import_bitsandbytes():
    try:
        import bitsandbytes as bnb  # noqa: F401

        # 版本有时在 __version__，有时没有，就尽量打印出来
        v = getattr(bnb, "__version__", None)
        print(f"[bnb] import ok, bitsandbytes version: {v}")
        return True
    except Exception as e:
        print(f"[bnb] import failed: {e}")
        return False


def probe_bitsandbytes_native_lib():
    """
    触发 bitsandbytes native library 的加载（最直接验证 GLIBC/CUDA 动态库兼容性）。
    """
    try:
        from bitsandbytes.cextension import get_native_library

        lib = get_native_library()
        print(f"[bnb] native library loaded successfully: {lib}")
        return True
    except Exception as e:
        print(f"[bnb] native library load failed: {repr(e)}")
        traceback.print_exc()
        return False


def load_reward_vlm(model_path: str, device: str):
    # device: "cpu" or "cuda"
    from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

    print(f"[load] processor from: {model_path}")
    processor = AutoProcessor.from_pretrained(model_path)

    print(f"[load] model from: {model_path}")
    print(f"[load] device_map={{'': '{device}'}}")
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        model_path,
        torch_dtype="auto",
        device_map={"": device},
    )
    model.eval()
    return model, processor


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--reward_model_name_or_path", required=True)
    parser.add_argument("--mode", default="auto", choices=["auto", "cpu", "cuda"])
    parser.add_argument("--local_files_only", action="store_true", help="Do not download anything")
    parser.add_argument("--probe_bnb_only", action="store_true", help="Only probe bitsandbytes native lib")
    parser.add_argument("--print_env", action="store_true")
    args = parser.parse_args()

    print("[env]")
    print("  python:", platform.python_version())
    print("  cuda visible:", os.environ.get("CUDA_VISIBLE_DEVICES"))
    print("  glibc:", get_glibc_version())

    if args.print_env:
        # 只打印和分布式/通信相关的关键信息
        for k in sorted(
            [
                "MASTER_ADDR",
                "MASTER_PORT",
                "RANK",
                "WORLD_SIZE",
                "LOCAL_RANK",
                "NCCL_DEBUG",
                "NCCL_IB_DISABLE",
                "NCCL_P2P_DISABLE",
                "NCCL_SOCKET_IFNAME",
                "LD_LIBRARY_PATH",
            ]
        ):
            if k in os.environ:
                print(f"  {k}={os.environ[k]}")

    ok_bnb = try_import_bitsandbytes()
    if not ok_bnb:
        print("[warn] bitsandbytes import failed; 4bit reward load will likely fail.")

    if args.probe_bnb_only:
        print("[probe] probing bitsandbytes native library only ...")
        probe_bitsandbytes_native_lib()
        print("[done]")
        return 0

    device_order = []
    if args.mode == "auto":
        device_order = ["cpu", "cuda"]
    elif args.mode == "cpu":
        device_order = ["cpu"]
    else:
        device_order = ["cuda"]

    last_err = None
    for dev in device_order:
        try:
            # 加速：尽量只使用本地文件，避免因 offline/网络导致额外等待
            os.environ["TRANSFORMERS_OFFLINE"] = "1" if args.local_files_only else os.environ.get(
                "TRANSFORMERS_OFFLINE", "0"
            )
            model, processor = load_reward_vlm(args.reward_model_name_or_path, dev)
            print(f"[success] loaded reward VLM on device={dev}")
            print("[done]")
            return 0
        except Exception as e:
            last_err = e
            print(f"[fail] loading on device={dev} failed with: {repr(e)}")
            traceback.print_exc()

    print("[error] all load attempts failed.")
    raise last_err


if __name__ == "__main__":
    raise SystemExit(main())

