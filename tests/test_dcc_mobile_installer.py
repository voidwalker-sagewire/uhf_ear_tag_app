import importlib.util
from pathlib import Path
import unittest
from unittest.mock import patch

spec=importlib.util.spec_from_file_location('dcc_mobile_installer',Path(__file__).with_name('apply_dcc_mobile_fix.py'))
m=importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)

class MobileInstallerTests(unittest.TestCase):
    def test_unknown_live_file_is_rejected_before_writes(self):
        with patch.object(m,'FILES',{'dcc-vet.html':(m.sha(b'old'),m.sha(b'new'))}):
            with self.assertRaisesRegex(RuntimeError,'Unrecognized live file'):
                m.validate('dcc-vet.html',b'other deployment',b'new')
            m.validate('dcc-vet.html',b'old',b'new')
            m.validate('dcc-vet.html',b'new',b'new')
    def test_download_checksum_is_checked(self):
        with patch.object(m,'FILES',{'dcc-vet.html':(m.sha(b'old'),m.sha(b'new'))}):
            with self.assertRaisesRegex(RuntimeError,'Release checksum mismatch'):
                m.validate('dcc-vet.html',b'old',b'truncated download')
    def test_piper_is_not_an_install_target(self):
        with patch.object(m.os,'geteuid',return_value=0),patch.object(m.socket,'gethostname',return_value='piper-tts'):
            with self.assertRaisesRegex(RuntimeError,'dave-brain-server'):
                m.require_host()
    def test_rollback_does_not_overwrite_a_concurrent_deployment(self):
        with patch.object(m,'read',return_value=b'concurrent'),patch.object(m,'put') as put:
            with self.assertRaisesRegex(RuntimeError,'rollback needs review'):
                m.restore('container',{'page':b'old'},{'page':b'new'})
            put.assert_not_called()
