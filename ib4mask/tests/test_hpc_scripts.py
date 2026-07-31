from pathlib import Path

import pytest


SCRIPTS = (
    Path("hpc/slurm/nuclei_array.sh"),
    Path("hpc/slurm/nuclei_finalize.sh"),
    Path("hpc/biowulf/submit_example.sh"),
    Path("hpc/biowulf/swarm_example.sh"),
    Path("hpc/biowulf/verify_release_job.sh"),
)


@pytest.mark.parametrize("path", SCRIPTS)
def test_hpc_script_has_strict_shell_and_no_private_paths(path):
    text = path.read_text(encoding="utf-8")
    assert "set -euo pipefail" in text
    assert "/data/" not in text
    assert "ohnukih" not in text.lower()
    assert "ssh " not in text and "plink " not in text


def test_slurm_array_maps_one_array_index_to_one_worker():
    text = SCRIPTS[0].read_text(encoding="utf-8")
    assert "module load apptainer" in text
    assert "/usr/local/current/apptainer/app_conf/sing_binds" in text
    assert text.index("module load apptainer") < text.index("apptainer exec")
    assert 'nuclei-worker "$MANIFEST"' in text
    assert "nuclei-worker --manifest" not in text
    assert '${SLURM_ARRAY_TASK_ID:?}' in text
    assert '--index "$SLURM_ARRAY_TASK_ID"' in text
    assert '--scratch-dir "$scratch"' in text
    assert '"$MANIFEST"' in text and '"$IB4MASK_IMAGE"' in text
    assert 'SCRATCH_ROOT:-${TMPDIR:-/tmp}' in text


def test_finalize_script_only_runs_finalize():
    text = SCRIPTS[1].read_text(encoding="utf-8")
    assert "module load apptainer" in text
    assert "/usr/local/current/apptainer/app_conf/sing_binds" in text
    assert text.index("module load apptainer") < text.index("apptainer exec")
    assert "nuclei-finalize" in text
    assert "nuclei-worker" not in text
    assert "nuclei-plan" not in text


def test_biowulf_submit_uses_array_lscratch_dependency_and_safe_polling():
    text = SCRIPTS[2].read_text(encoding="utf-8")
    for required in (
        '/usr/local/current/apptainer/app_conf/sing_binds',
        'python3 - "$manifest"',
        'json.load',
        'readlink -f "${RUN_DIR}/manifest.json"',
        '--array="0-$((task_count - 1))%10"',
        '--cpus-per-task=2',
        '--mem=12g',
        '--gres=lscratch:40',
        '--time=06:00:00',
        'LOG_DIR="${LOG_DIR:-${RUN_DIR}/logs}"',
        '--output="${LOG_DIR}/nuclei-array-%A_%a.out"',
        '--error="${LOG_DIR}/nuclei-array-%A_%a.err"',
        '--output="${LOG_DIR}/nuclei-finalize-%j.out"',
        '--error="${LOG_DIR}/nuclei-finalize-%j.err"',
        'afterany',
        'squeue -u "$USER"',
        'sleep 120',
    ):
        assert required in text
    assert "apptainer exec" not in text
    assert "manifest-info" not in text
    assert "nuclei-worker" not in text
    assert "nuclei-finalize --manifest" not in text


def test_swarm_is_clearly_example_only_and_submits_worker_commands():
    text = SCRIPTS[3].read_text(encoding="utf-8")
    assert "example-only" in text.lower()
    assert "swarm" in text
    assert "nuclei-worker" in text
    assert "nuclei-worker --manifest" not in text
    assert "--gres=lscratch:40" in text


def test_biowulf_release_verification_builds_with_singularity_proot_then_verifies_with_apptainer():
    text = SCRIPTS[4].read_text(encoding="utf-8")
    assert "#SBATCH" in text
    assert "module load singularity" in text
    assert 'singularity build "$image" containers/Apptainer.def' in text
    assert "--remote" not in text
    assert "module load apptainer" in text
    assert text.index("singularity build") < text.index("module load apptainer")
    assert text.index("singularity build") < text.index(
        "/usr/local/current/apptainer/app_conf/sing_binds"
    )
    assert "Required wheel is missing" in text
    assert "dist/ib4mask-0.3.0.dev0-py3-none-any.whl" in text
    assert "bash -n" in text
    assert "containers/verify_container.sh" in text
