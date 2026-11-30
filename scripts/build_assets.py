"""Convert the Indomitus arm and ERC panel from the rover repo (xacro/URDF) into MuJoCo MJCF.

Run with `python -m scripts.build_assets --rover-repo /path/to/indomitus-rover-core`.
Without `--rover-repo` the rover repo is cloned at ROVER_COMMIT into `.cache/`.

Steps:
  1. expand the xacro files into plain URDF (no ROS needed, uses the `xacro` pip package);
  2. drop the blocks MuJoCo does not understand (ros2_control, gazebo, ArUco decal .obj visuals);
  3. decimate heavy STL meshes (MuJoCo accepts at most 200k faces; fewer faces = faster contacts);
  4. compile each URDF with MuJoCo and save it as MJCF into `assets/indomitus/`.

The outputs are committed, so this script is only needed when the rover repo changes.
Extra dependencies: `pip install -r requirements-assets.txt`.
"""
import argparse
import re
import shutil
import subprocess
from pathlib import Path

import mujoco
import trimesh
import xacro

ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = ROOT / "assets" / "indomitus"
ROVER_URL = "https://github.com/UCUSpaceRobotics/indomitus-rover-core.git"
ROVER_COMMIT = "62c5ea825093754363088734119c83bec1dee0ee"

# Contacts use boxes (src/scene.py), so the face budget only trades render quality for repo size
MAX_FACES = 8000
# At 8000 faces the detailed panel.stl gets sliver triangles that show as lines across the face
MAX_FACES_PER_MESH = {"panel.stl": 60000}

PACKAGES = {
    "arm_description": "src/arm/arm_description",
    "panel_description": "src/panel/panel_description",
}
MODELS = {
    "arm": ("arm_description", "urdf/arm_standalone.urdf.xacro",
            {"end_effector": "jaw", "sim": "false", "camera": "false"}),
    "panel": ("panel_description", "urdf/panel_standalone.urdf.xacro", {"sim": "false"}),
}


def get_rover_repo(path: str | None) -> Path:
    """Return the rover repo path, cloning it at ROVER_COMMIT when no path is given."""
    if path:
        return Path(path).resolve()
    repo = ROOT / ".cache" / "indomitus-rover-core"
    if not repo.exists():
        subprocess.run(["git", "clone", ROVER_URL, str(repo)], check=True)
    subprocess.run(["git", "-C", str(repo), "checkout", "--quiet", ROVER_COMMIT], check=True)
    return repo


def expand_xacro(repo: Path, package: str, rel_file: str, args: dict) -> str:
    """Expand a xacro file into URDF text, resolving $(find pkg) without ROS."""
    src = repo / PACKAGES[package] / rel_file
    text = src.read_text()
    for pkg, pkg_dir in PACKAGES.items():
        text = text.replace(f"$(find {pkg})", str(repo / pkg_dir))
    # xacro resolves includes relative to the file, so the copy lives next to the original
    tmp = src.with_name(f"_mujoco_{src.name}")
    tmp.write_text(text)
    try:
        doc = xacro.process_file(str(tmp), mappings=args)
    finally:
        tmp.unlink()
    return doc.toprettyxml(indent="  ")


def clean_urdf(urdf: str) -> str:
    """Remove the URDF parts MuJoCo's parser cannot use."""
    urdf = re.sub(r"<ros2_control.*?</ros2_control>", "", urdf, flags=re.S)
    urdf = re.sub(r"<gazebo.*?</gazebo>", "", urdf, flags=re.S)
    # ArUco decals are zero-volume .obj quads that MuJoCo rejects
    urdf = re.sub(r"<visual>(?:(?!</visual>).)*?\.obj.*?</visual>", "", urdf, flags=re.S)
    return urdf


def copy_meshes(repo: Path, urdf: str, mesh_dir: Path) -> str:
    """Copy (and decimate if needed) every referenced STL; point the URDF at the copies by basename."""
    for pkg, pkg_dir in PACKAGES.items():
        prefix = f"package://{pkg}/"
        for rel in sorted(set(re.findall(re.escape(prefix) + r'([^"]+\.stl)', urdf))):
            src = repo / pkg_dir / rel
            dst = mesh_dir / src.name
            if not dst.exists():
                mesh = trimesh.load(src)
                budget = MAX_FACES_PER_MESH.get(src.name, MAX_FACES)
                if len(mesh.faces) > budget:
                    print(f"  decimate {src.name}: {len(mesh.faces)} -> {budget} faces")
                    mesh = mesh.simplify_quadric_decimation(face_count=budget)
                mesh.export(dst)
            urdf = urdf.replace(prefix + rel, src.name)
    return urdf


def compile_to_mjcf(name: str, urdf: str) -> None:
    """Compile the URDF with MuJoCo and save the result as MJCF."""
    # fusestatic=false keeps fixed links such as arm_tcp_link
    compiler = ('<mujoco><compiler meshdir="meshes" discardvisual="false" '
                'fusestatic="false" strippath="true"/></mujoco>')
    urdf = re.sub(r"(<robot[^>]*>)", r"\1" + compiler, urdf, count=1)
    tmp = OUT_DIR / f"_{name}.urdf"
    tmp.write_text(urdf)
    try:
        model = mujoco.MjModel.from_xml_path(str(tmp))
    finally:
        tmp.unlink()
    out = OUT_DIR / f"{name}.xml"
    mujoco.mj_saveLastXML(str(out), model)
    print(f"  saved {out.relative_to(ROOT)}: {model.nbody} bodies, {model.njnt} joints")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--rover-repo", help="local clone of indomitus-rover-core")
    args = parser.parse_args()

    repo = get_rover_repo(args.rover_repo)
    if OUT_DIR.exists():
        shutil.rmtree(OUT_DIR)
    mesh_dir = OUT_DIR / "meshes"
    mesh_dir.mkdir(parents=True)
    shutil.copy(repo / "LICENSE", OUT_DIR / "LICENSE")

    for name, (package, rel_file, xacro_args) in MODELS.items():
        print(f"{name}:")
        urdf = clean_urdf(expand_xacro(repo, package, rel_file, xacro_args))
        urdf = copy_meshes(repo, urdf, mesh_dir)
        compile_to_mjcf(name, urdf)

    commit = subprocess.run(["git", "-C", str(repo), "rev-parse", "HEAD"],
                            capture_output=True, text=True).stdout.strip()
    (OUT_DIR / "SOURCE.txt").write_text(
        f"Generated by scripts/build_assets.py from {ROVER_URL}\ncommit {commit}\n"
        "Original models: Copyright (c) 2026 UCU Space Robotics, MIT License (see LICENSE).\n"
    )


if __name__ == "__main__":
    main()
