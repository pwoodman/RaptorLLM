"""Exercise real Git worktrees so an incomplete release fails before a tag is pushed."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from scripts.release_guard import audit, git, inventory, rev


class ReleaseReview(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = root = Path(temp.name).resolve() / "release candidate"
        root.mkdir()
        git(root, "init", "-q", "-b", "main")
        git(root, "config", "user.name", "test")
        git(root, "config", "user.email", "test@example.invalid")
        git(root, "config", "commit.gpgsign", "false")
        (root / "drive").mkdir()
        (root / "drive/version.txt").write_text("1.4.0\n")
        (root / ".github").mkdir()
        self.file = root / ".github/release-worktrees.json"
        self.save({})
        self.other = root.parent / "native desktop"
        git(root, "worktree", "add", "-q", "-b", "codex/native", str(self.other))

    def save(self, review):
        self.file.write_text(json.dumps({"version": "1.4.0", "review": review}))
        git(self.root, "add", ".")
        git(self.root, "commit", "-qm", "review")

    def test_untracked_staged_and_further_changes(self):
        self.assertEqual(audit(self.root), [])
        source = self.other / "desktop.rs"
        source.write_text("window")
        self.assertTrue(audit(self.root))
        review = inventory(self.root)
        self.assertNotIn(str(self.other), json.dumps(review))
        review["codex/native"].update(decision="deferred", reason="Waiting for a window test")
        self.save(review)
        self.assertEqual(audit(self.root), [])
        source.write_text("revised")
        self.assertTrue(audit(self.root))
        source.write_text("window")
        git(self.other, "add", "desktop.rs")
        self.assertTrue(audit(self.root))
        git(self.other, "commit", "-qm", "desktop")
        self.assertTrue(audit(self.root))
        git(self.root, "worktree", "remove", str(self.other))
        self.assertTrue(audit(self.root))

    def test_tag_must_match_main_and_version(self):
        git(self.root, "update-ref", "refs/remotes/origin/main", "HEAD")
        self.assertEqual(audit(self.root, "v1.4.0"), [])
        self.assertTrue(audit(self.root, "v1.3.0"))
        (self.root / "change").write_text("new")
        self.assertTrue(audit(self.root))
        self.save({})
        self.assertTrue(audit(self.root, "v1.4.0"))

    def test_remote_task_and_evidence(self):
        (self.other / "icon").write_bytes(b"\0icon")
        git(self.other, "add", "icon")
        git(self.other, "commit", "-qm", "icon")
        git(self.root, "update-ref", "refs/remotes/origin/codex/native", rev(self.other, "HEAD"))
        review = inventory(self.root)
        self.assertEqual(set(review), {"codex/native", "origin/codex/native"})
        for row in review.values():
            row.update(decision="integrated", reason="Included", evidence=["missing.rs"])
        self.save(review)
        self.assertTrue(any("Missing tracked evidence" in e for e in audit(self.root)))
        for row in review.values():
            row["evidence"] = ["drive/version.txt"]
        self.save(review)
        self.assertEqual(audit(self.root), [])

    def test_detached_worktree(self):
        git(self.other, "switch", "-q", "--detach")
        (self.other / "pending").write_text("new")
        self.assertTrue(any(name.startswith("detached/") for name in inventory(self.root)))

    def test_changed_version_requires_new_review(self):
        (self.root / "drive/version.txt").write_text("1.5.0\n")
        self.save({})
        self.assertTrue(any("1.5.0" in e for e in audit(self.root)))

    def test_staged_deletion_and_missing_rationale(self):
        git(self.other, "rm", "-q", "drive/version.txt")
        review = inventory(self.root)
        review["codex/native"].update(decision="superseded", reason="")
        self.save(review)
        self.assertTrue(any("rationale" in e for e in audit(self.root)))
