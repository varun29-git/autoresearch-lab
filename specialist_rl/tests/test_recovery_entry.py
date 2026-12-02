import errno
import os
import unittest
from unittest import mock

from specialist_rl.recovery_entry import constrain_crash_artifacts


class RecoveryContainmentTests(unittest.TestCase):
    def test_readonly_root_is_verified_before_gpu_import(self):
        with mock.patch.dict(os.environ,{'CI1_REQUIRE_READONLY_ROOT':'1'}), \
             mock.patch('specialist_rl.recovery_entry.resource.setrlimit') as limit, \
             mock.patch('specialist_rl.recovery_entry.os.chdir') as change, \
             mock.patch('specialist_rl.recovery_entry.Path.open',side_effect=OSError(errno.EROFS,'read-only')):
            constrain_crash_artifacts()
            limit.assert_called_once()
            change.assert_called_once_with('/')
            self.assertEqual(os.environ['HSA_DISABLE_COREDUMP_ON_EXCEPTION'],'1')
            self.assertEqual(os.environ['HSA_COREDUMP_PATTERN'],'/dev/null')

    def test_permission_denial_is_not_mistaken_for_readonly_root(self):
        with mock.patch.dict(os.environ,{'CI1_REQUIRE_READONLY_ROOT':'1'}), \
             mock.patch('specialist_rl.recovery_entry.resource.setrlimit'), \
             mock.patch('specialist_rl.recovery_entry.Path.open',side_effect=PermissionError(errno.EACCES,'denied')):
            with self.assertRaisesRegex(RuntimeError,'mounted read-only'):
                constrain_crash_artifacts()

    def test_writable_root_refuses_gpu_startup(self):
        with mock.patch.dict(os.environ,{'CI1_REQUIRE_READONLY_ROOT':'1'}), \
             mock.patch('specialist_rl.recovery_entry.resource.setrlimit'), \
             mock.patch('specialist_rl.recovery_entry.Path.open',mock.mock_open()), \
             mock.patch('specialist_rl.recovery_entry.Path.unlink'):
            with self.assertRaisesRegex(RuntimeError,'writable root'):
                constrain_crash_artifacts()


if __name__=='__main__':unittest.main()
