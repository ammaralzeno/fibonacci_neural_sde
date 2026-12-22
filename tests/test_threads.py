import subprocess
import sys

SCRIPTS = ("generate_samples", "generate_samples_multi", "train_neural_SDE", "train_neural_SDE_multi", "evaluate_multi")


def test_importing_scripts_leaves_thread_settings_alone():
    code = "import torch; torch.set_num_threads(3); before = torch.get_num_interop_threads(); "
    code += "".join(f"import experiments.neural_SDE.{name}; " for name in SCRIPTS)
    code += "assert (torch.get_num_threads(), torch.get_num_interop_threads()) == (3, before)"
    subprocess.run([sys.executable, "-c", code], check=True)
