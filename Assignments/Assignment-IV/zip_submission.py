import os
import shutil


submission_dir = "submission"
if not os.path.isdir(submission_dir):
    raise RuntimeError("submission/ does not exist. Run code/run_assignment4.py first.")

archive_path = shutil.make_archive("submission", "zip", submission_dir)
print("Created {}".format(archive_path))
