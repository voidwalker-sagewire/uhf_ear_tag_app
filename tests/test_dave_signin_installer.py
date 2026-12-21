import importlib.util
from pathlib import Path
import unittest
import subprocess
from unittest.mock import patch

spec=importlib.util.spec_from_file_location('signin_install',Path(__file__).with_name('apply_dave_signin_fix.py'))
install=importlib.util.module_from_spec(spec);spec.loader.exec_module(install)


class StaticInstallerTests(unittest.TestCase):
    def test_reviewed_payload_matches_local_files(self):
        for name,(_,expected) in install.FILES.items():
            result=subprocess.run(['git','show',install.REVISION+':'+name],capture_output=True)
            if result.returncode:self.skipTest('Historical sign-in payload is not present in this checkout')
            self.assertEqual(install.sha(result.stdout),expected,name)

    def test_rollback_restores_button_page_before_callback_and_script(self):
        before={name:('old '+name).encode() for name in install.FILES};after={name:('new '+name).encode() for name in install.FILES}
        current=after.copy();written=[]
        def put(cid,name,data):current[name]=data;written.append(name)
        with patch.object(install,'read',side_effect=lambda cid,name:current[name]),patch.object(install,'put',side_effect=put):
            install.restore('scanner',before,after)
        self.assertEqual(current,before);self.assertEqual(written[0],'vet.html');self.assertEqual(written[-1],'dcc-records.js')

    def test_rollback_does_not_overwrite_unrelated_new_code(self):
        before={'vet.html':b'old'};after={'vet.html':b'new'}
        with patch.object(install,'read',return_value=b'changed elsewhere'),patch.object(install,'put') as put:
            with self.assertRaises(RuntimeError):install.restore('scanner',before,after)
            put.assert_not_called()


if __name__=='__main__':unittest.main()
