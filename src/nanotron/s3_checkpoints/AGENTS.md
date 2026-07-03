# S3 CHECKPOINTS — `src/nanotron/s3_checkpoints/`

**3 files, 481 total lines** | Async S3 checkpoint upload/download via s5cmd + fsspec.

## OVERVIEW

Two layers: `fsspec.py` wraps `fsspec` for generic filesystem I/O (local, S3), and `s3_mover.py` provides a background-process state machine for uploading/downloading checkpoints via `s5cmd` with distributed coordination.

## STRUCTURE

| File | Lines | Role |
|------|-------|------|
| `__init__.py` | 4 | Exports `S3Mover`, `fs_open`, `fs_copy`, `check_path_is_local` |
| `fsspec.py` | 38 | `get_filesystem_and_path`, `fs_open`, `fs_copy`, `check_path_is_local` |
| `s3_mover.py` | 439 | `S3Mover`: async S3 upload/download state machine |

## PUBLIC API

- `S3Mover` — background upload/download manager. States: `IDLE → UPLOADING/DOWNLOADING → REMOVING_CHECKPOINT → IDLE`. Uses `s5cmd` CLI. `dummy=True` for non-participating processes
- `fs_open` / `fs_copy` — context manager / copy helper for any `fsspec` filesystem
- `check_path_is_local` — returns `True` if path resolves to `LocalFileSystem`
- `start_uploading(sub_folder)` / `start_downloading()` — launch async `s5cmd cp` subprocess; poll via `update()`
- `wait_for_completion()` / `distributed_wait_for_completion(group)` — blocking wait; distributed variant uses `all_gather` + `barrier`

## CONVENTIONS

- **s5cmd**: external binary for S3. Configurable path, numworkers, concurrency, credentials
- **File locking**: `filelock.FileLock` on checkpoint dir to prevent concurrent upload/remove races
- **Dummy mode**: `S3Mover(dummy=True)` → `DummyPopen` no-op. One active process per node
- **Post-upload callback**: optional callable invoked with s5cmd results after upload
- **Local path**: expects `/scratch/`; warns otherwise

## ANTI-PATTERNS

- **`fsspec.py:11` — `mode` argument**: adds `.0.part` suffix when passed to `get_fs_token_paths` with `w`. Documented: "DO NOT USE `mode` argument"
- **`s3_mover.py:60-68` — `DummyPopen`**: hardcoded success (poll=0). API changes silently break dummy mode
- **`s3_mover.py:313` — `glob.glob("*.*")`**: misses extensionless files in local vs s5cmd file count
- **`s3_mover.py:356-358` — stdout parsing**: fragile `rm -rfv` output parsing; locale-dependent (`"directory"` English check)
- **`s3_mover.py:143` — `os.set_blocking`**: non-blocking pipe read; `get_current_stdout` may return partial output
