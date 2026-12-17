---
name: glebe-connector-workspace-files
skill_type: skill
description: >-
  Browse, read, write, create, rename and delete files of an open workspace through the workspace_files_list, workspace_files_stat, workspace_files_read, workspace_files_write, workspace_files_create, workspace_files_rename and workspace_files_delete tools. Do NOT use to open, close or trust a workspace (glebe-connector-workspace-session).
license: MIT
tags: [workspace, files, edit, mcp]
metadata:
  author: Knuckles-Team
  version: '1.0.0'
---
# Workspace host: files

Scope: every path is relative to the workspace root and is resolved inside it. A path that leaves the root, by a parent segment or a link, is refused.

## When to use
- List a directory page by page, stat a path, and read a byte range of a file.
- Write a file against the revision you read, create a file or directory, rename and delete.

## When NOT to use
- Opening, closing or trusting a workspace: `glebe-connector-workspace-session`.

## Tools
| Tool | Effect | Key parameters |
|---|---|---|
| `workspace_files_list` | read | `workspace_id`, `path`, `cursor` |
| `workspace_files_stat` | read | `workspace_id`, `path` |
| `workspace_files_read` | read | `workspace_id`, `path`, `offset`, `length` |
| `workspace_files_write` | write | `workspace_id`, `path`, `content`, `if_match`, `idempotency_key` |
| `workspace_files_create` | write | `workspace_id`, `path`, `idempotency_key`, `kind`, `content` |
| `workspace_files_rename` | write | `workspace_id`, `path`, `new_path`, `idempotency_key` |
| `workspace_files_delete` | write | `workspace_id`, `path`, `idempotency_key`, `recursive`, `confirm` |

## Procedure
1. List the directory, following `next_cursor` until it is empty.
2. Read the file. Keep its `rev`.
3. Write with `if_match` set to that `rev`. On `FILE_CONFLICT` read again, merge, and write once more; never write without `if_match` over a file you read.
4. Read the file back and compare its `rev` with the one the write returned.
5. A recursive delete needs `confirm` and the workspace path of the directory; ask the requester first.

## Refusals
- `PATH_ESCAPE`: the path resolves outside the workspace root.
- `FILE_NOT_FOUND`: no file has the path.
- `FILE_CONFLICT`: the file changed since the revision given.
- `FILE_TOO_LARGE`: the file is over the size limit; read it in ranges.
- `WORKSPACE_NOT_FOUND` and `WORKSPACE_FORBIDDEN`: as in the session skill.

## Secrets
A file that looks like a secret carries `secret_hint` in its entry. Do not copy its content into a message or another file.
