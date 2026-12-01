"""Record group identity at the real process-group signal in the diagnostic probe."""

import json
import os
from pathlib import Path

import psutil


def install(output):
    killpg = os.killpg

    def observe(group, sig):
        row = {"target_group": group, "signal": int(sig), "caller_uid": os.geteuid()}
        try:
            killpg(group, sig)
        except PermissionError as error:
            row["errno"] = error.errno
            members = []
            for proc in psutil.process_iter():
                try:
                    if os.getpgid(proc.pid) == group:
                        members.append(
                            proc.as_dict(
                                attrs=["pid", "ppid", "name", "status", "uids", "create_time"]
                            )
                        )
                except (
                    ProcessLookupError,
                    PermissionError,
                    psutil.NoSuchProcess,
                    psutil.AccessDenied,
                ):
                    continue
            row["members_after_denial"] = members
            raise
        except ProcessLookupError:
            row["group_disappeared"] = True
            raise
        else:
            row["delivered"] = True
        finally:
            with Path(output).open("a", encoding="utf-8") as stream:
                print(json.dumps(row), file=stream)

    os.killpg = observe
