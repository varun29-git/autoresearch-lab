import hashlib
import io

import pytest

from spark_cpt.qad_materialize import download,location,claim_output


def test_materialized_paths_follow_the_actual_reader_and_reject_external_data(tmp_path):
    key,path=location('s3://owned/dataset/corrections/code/train/en_code/shards/part-000001.uint16',
                       'owned','dataset',tmp_path,'train')
    assert key=='dataset/corrections/code/train/en_code/shards/part-000001.uint16'
    assert path==tmp_path/'train/en_code/part-000001.uint16'
    with pytest.raises(ValueError,match='outside approved'):
        location('s3://other/dataset/train/en_code/shards/part-000001.uint16','owned','dataset',tmp_path,'train')


def test_corrupt_download_never_replaces_an_existing_file(tmp_path):
    class Body(io.BytesIO):
        def iter_chunks(self,chunk_size): yield self.read()
    class Client:
        def get_object(self,**_): return {'Body':Body(b'wrong')}
    target=tmp_path/'part.uint16'; target.write_bytes(b'previous')
    spec=dict(bytes=5,sha256=hashlib.sha256(b'right').hexdigest())
    with pytest.raises(ValueError,match='immutable descriptor'): download(Client(),'owned','key',spec,target)
    assert target.read_bytes()==b'previous'
    assert not list(tmp_path.glob('*.download-*'))
    target.unlink()
    with pytest.raises(ValueError,match='checksum differs'): download(Client(),'owned','key',spec,target)


def test_partial_materializations_cannot_mix_releases(tmp_path):
    claim_output(tmp_path,'first')
    (tmp_path/'train').mkdir()
    claim_output(tmp_path,'first')
    with pytest.raises(ValueError,match='different release'): claim_output(tmp_path,'second')
