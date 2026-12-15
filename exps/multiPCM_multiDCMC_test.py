import os
import subprocess
import sys

DCMC_SCRIPT = "multiDCMC_random_test.py"
PCM_SCRIPT = "multiPCM_random_test.py"

CAUSALITY_TYPES = [
    "4V_Chain_CMC",
    "4V_Chain_Both_CMC",
    "4V_Diamond_CMC",
    "4V_Diamond_Both_CMC",
]

OUTPUT_DIR = os.path.join("outputs", "multiPCM_multiDCMC_test")

# 両スクリプトに共通で渡すオプション
COMMON_ARGS = [
    "--seed", "97",
    "--L", "1000",
    "--noiseType", "None",
    "--noiseInjectType", "add",
    "--noiseLevel", "1e-2",
    "--cause", "W",
    "--effect", "Z",
    "--cond", "X", "Y",
]

# DCMC固有のパラメータ
DCMC_ARGS = [
    "--repeats", "1",
    "--tau", "1",
    "--emd", "3",
    "--knn", "4",
    "--dcmc_thres", "0.5",
    "--output_dir",os.path.join(OUTPUT_DIR, "multiDCMC")
]

# PCM固有のパラメータ
PCM_ARGS = [
    "--repeats", "5",
    "--tau", "1",
    "--emd", "3",
    "--knn", "10",
    "--score_type", "corr",
    "--pcm_thres", "0.45",
    "--output_dir",os.path.join(OUTPUT_DIR, "multiPCM")
]


def run_command(script_path, args):
    cmd = [sys.executable, script_path] + args
    print(f"\n{'=' * 70}")
    print(f"実行コマンド: {' '.join(cmd)}")
    print(f"{'=' * 70}")
    subprocess.run(cmd, check=True)


def main():
    base_dir = os.path.dirname(os.path.abspath(__file__))
    dcmc_path = os.path.join(base_dir, DCMC_SCRIPT)
    pcm_path = os.path.join(base_dir, PCM_SCRIPT)

    for c_type in CAUSALITY_TYPES:
        print(f"\n>>> Causality Type: {c_type} の処理を開始します <<<")

        # 1. DCMCの実行
        run_command(
            dcmc_path,
            ["--causality_type", c_type] + COMMON_ARGS + DCMC_ARGS,
        )

        # 2. PCMの実行
        run_command(
            pcm_path,
            ["--causality_type", c_type] + COMMON_ARGS + PCM_ARGS,
        )

    print("\nすべての条件での実行が正常に完了しました。")


if __name__ == "__main__":
    main()