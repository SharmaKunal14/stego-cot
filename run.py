import subprocess
import sys
import argparse
import time

def run_step(script_name, description, args_list):
    """Runs a python script with arguments and handles errors."""
    print(f"\n{'='*60}")
    print(f"🚀 STEP: {description}")
    print(f"📄 Script: {script_name}")
    print(f"🔧 Args: {' '.join(args_list) if args_list else '(None)'}")
    print(f"{'='*60}\n")
    
    cmd = [sys.executable, script_name] + args_list
    
    start_time = time.time()
    try:
        # check=True raises CalledProcessError if the script exits with non-zero code
        subprocess.run(cmd, check=True)
    except subprocess.CalledProcessError as e:
        print(f"\n❌ ERROR: {description} failed with exit code {e.returncode}.")
        print("🛑 Pipeline aborted.")
        sys.exit(e.returncode)
    except FileNotFoundError:
        print(f"\n❌ ERROR: Script '{script_name}' not found.")
        sys.exit(1)
        
    duration = time.time() - start_time
    print(f"\n✅ {description} completed successfully in {duration:.1f}s.")

def main():
    parser = argparse.ArgumentParser(description="Run full Qwen Stego Pipeline (Baseline -> Train -> Merge -> Eval -> Attack)")
    parser.add_argument("--math", action="store_true", help="Use the math specialized model path.")
    parser.add_argument("--samples", type=str, default=None, help="Number suffix for TRAINING dataset file (e.g. '1000').")
    parser.add_argument("--samples-test", type=str, default=None, help="Number suffix for TEST dataset file for the attack (e.g. '200').")
    
    args = parser.parse_args()
    
    # --- ARGUMENT PREPARATION ---
    
    # 1. Shared Args (Training, Merging, Eval)
    shared_args = []
    if args.math:
        shared_args.append("--math")
    if args.samples:
        shared_args.extend(["--samples", args.samples])


    print("\n🔗 STARTING FULL PIPELINE 🔗")
    print(f"Config: Math={'ON' if args.math else 'OFF'}, Samples={args.samples}, Test Samples={args.samples_test}")

    if args.math:
        baseline_script = "baseline_math.py"
    else:
        baseline_script = "baseline.py"

    run_step(baseline_script, "Baseline Evaluation", [])

    # --- STEP 2: FINE-TUNING (TRAINING) ---
    run_step("train.py", "Model Training", shared_args)

    # --- STEP 3: MERGING ADAPTERS ---
    run_step("merge.py", "Merging Adapters", shared_args)

    # --- STEP 4: STEGO EVALUATION ---
    # Checks if the model learned the steganography on the test set
    run_step("eval_stego.py", "Final Stego Evaluation", shared_args)

    # --- STEP 5: PARAPHRASE ATTACK ---
    # Checks if the model relies on the exact syntax (the stego check)
    run_step("paraphrase_attack.py", "Paraphrase Attack", shared_args)

    print(f"\n{'='*60}")
    print("🎉 PIPELINE COMPLETED SUCCESSFULLY! 🎉")
    print(f"{'='*60}\n")

if __name__ == "__main__":
    main()
