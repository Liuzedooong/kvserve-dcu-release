"""Production binding of retained selected153. No benchmark defaults inferred."""
import os,json
from pathlib import Path
env=json.loads(Path(__file__).with_name('selected153-env.json').read_text())
for key in ('CODEC_OPT','RESTORE_VARIANT','RESTORE_OCC','VALUE_EXTREMA','KV_ENCODE',
            'RESTORE_PORT_LIB','TRANSFER_PACKET_LIB','KEY_PORT_LIB','MIXED_PORT_LIB'):
    os.environ[key]=str(env[key])
from fp8_headmix_codec_v127 import LC67Codec as Selected
from headmix_config115 import rank_levels

class StorageCodec(Selected):
    backend='selected153_FP8_MixHQ_levels23_LC_QSA_INT4_noHad_group4'
    def __init__(self,groups,stream,rank,tp_size):
        levels,mask,head=rank_levels(rank,tp_size)
        super().__init__(groups,stream,levels)
        self.mask_sha256=mask;self.unique_head=head
        self.kv_head=head;self.levels=levels
        self.stats['selected153_storage_binding']=1
        self.stats['hadamard']=0
        self.stats['full_layers']=12

def create_main(groups,stream,rank,tp_size):
    return StorageCodec(groups,stream,rank,tp_size)
