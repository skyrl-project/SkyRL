from shlex import quote


def patch_application_command(patch_path: str) -> str:
    """Build the shell command used to apply an agent patch in the testbed."""
    # A conflicting three-way apply writes conflict entries even after a successful
    # --check. Merge against a snapshot of the tracked worktree in a separate index.
    return f"""(
        patch_file={quote(patch_path)}
        if git apply -v "$patch_file" || (
            patch_tmp=$(mktemp -d) &&
            trap 'rm -f -- "$patch_tmp/index" "$patch_tmp/merged.diff"; rmdir -- "$patch_tmp"' EXIT &&
            (
                export GIT_INDEX_FILE="$patch_tmp/index"
                git read-tree HEAD &&
                git add -u &&
                base=$(git write-tree) &&
                git apply -v --cached --3way "$patch_file" &&
                git diff --cached --binary "$base" > "$patch_tmp/merged.diff"
            ) &&
            if [ -s "$patch_tmp/merged.diff" ]; then
                git apply -v "$patch_tmp/merged.diff"
            fi
        ) || (
            echo 'Failed to apply patch with git apply, trying with patch command...' &&
            patch --batch --forward --dry-run --fuzz=5 -p1 -i "$patch_file" &&
            patch --batch --forward --fuzz=5 -p1 -i "$patch_file"
        ); then
            echo 'APPLY_PATCH_PASS'
        else
            echo 'APPLY_PATCH_FAIL'
        fi
    )"""
