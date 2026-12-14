import json, tempfile, threading, unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import patch
from scripts import replay_jetson_voice_benchmark as runner
import hashlib

class Handler(BaseHTTPRequestHandler):
    requests=[]
    def do_POST(self):
        n=int(self.headers['Content-Length']); body=self.rfile.read(n)
        self.__class__.requests.append((self.path,self.headers.get('Content-Type'),body))
        rid=self.headers.get('X-Request-ID')
        if self.path=='/transcribe': data={'text':'frozen command','tokens':4}
        else:
            boundary=self.headers['Content-Type'].split('boundary=',1)[1].encode()
            image_part=next(part for part in body.split(b'--'+boundary) if b'filename="screen.png"' in part)
            image=image_part.split(b'\r\n\r\n',1)[1].removesuffix(b'\r\n')
            data={'request_id':rid,'image_sha256':hashlib.sha256(image).hexdigest(),
                  'action':{'type':'click','x':0.25,'y':0.75},
                  'timings_ms':{'decode_preprocess':1.0,'selector':1.0,'model_forward':2.5,'point_decode':0.1,'total_server':5.0},
                  'model':{'token_count':7}}
        raw=json.dumps(data).encode();self.send_response(200);self.send_header('Content-Type','application/json');self.send_header('Content-Length',str(len(raw)));self.end_headers();self.wfile.write(raw)
    def log_message(self,*args): pass

class ReplayTest(unittest.TestCase):
    def test_modes_local_stubs_and_prepare_identity(self):
        Handler.requests=[]; server=ThreadingHTTPServer(('127.0.0.1',0),Handler);threading.Thread(target=server.serve_forever,daemon=True).start()
        try:
            with tempfile.TemporaryDirectory() as td:
                base=Path(td); wav=base/'a.wav';png=base/'a.png';wav.write_bytes(b'RIFFwav');png.write_bytes(b'PNG')
                pairs=[{'task_id':f'FF-0{i}','audio':wav,'image':png,'request_id_base':f'FF-0{i}'} for i in range(1,4)]
                with patch.object(runner,'load_pairs',return_value=pairs):
                    for mode in ('legacy','unified'):
                        out=base/mode
                        args=['--mode',mode,'--arm-id','test','--output-dir',str(out),'--speech-url',f'http://127.0.0.1:{server.server_port}','--ground-url',f'http://127.0.0.1:{server.server_port}','--warmups','1','--repeats','1']
                        with patch('sys.argv',['runner',*args]): self.assertEqual(runner.main(),0)
                        rows=[json.loads(x) for x in (out/'requests.jsonl').read_text().splitlines()]
                        self.assertEqual(len(rows),6);self.assertEqual(sum(r['warmup'] for r in rows),3)
                        self.assertTrue(all(r['failure'] is None and r['client_total_ms']>=0 and all(c['client_rtt_ms']>=0 for c in r['calls']) for r in rows))
                        self.assertEqual(len(rows[0]['calls']),2 if mode=='legacy' else 1)
                        self.assertEqual(len(json.loads((out/'identity.json').read_text())['inputs']),3)
        finally: server.shutdown();server.server_close()

    def test_pc_whisper_is_persistent_and_sends_one_ground_post_per_trial(self):
        Handler.requests=[]; server=ThreadingHTTPServer(('127.0.0.1',0),Handler);threading.Thread(target=server.serve_forever,daemon=True).start()
        class Recognizer:
            instances=0
            def __init__(self,*args,**kwargs):
                type(self).instances+=1
            def transcribe_wav(self,wav):
                return {'text':'local transcript','inference_ms':12.0,'audio_duration_seconds':1.0,
                        'real_time_factor':0.012,'model':'Systran/faster-whisper-tiny.en','provider':'cpu',
                        'quantization':'int8','num_threads':2}
        fw=ModuleType('faster_whisper');fw.__version__='test-version'
        ct=ModuleType('ctranslate2');ct.__version__='test-version'
        try:
            with tempfile.TemporaryDirectory() as td:
                base=Path(td); wav=base/'a.wav';png=base/'a.png';wav.write_bytes(b'RIFFwav');png.write_bytes(b'PNG image')
                pairs=[{'task_id':f'FF-0{i}','audio':wav,'image':png,'request_id_base':f'FF-0{i}'} for i in range(1,4)]
                with patch.object(runner,'load_pairs',return_value=pairs), \
                     patch.object(runner,'SpeechRecognizer',Recognizer), \
                     patch.object(runner.importlib.metadata,'version',side_effect=lambda name:'test-version'), \
                     patch.dict('sys.modules',{'faster_whisper':fw,'ctranslate2':ct}):
                    out=base/'pc-whisper'
                    args=['--mode','pc-whisper','--arm-id','pc-test','--output-dir',str(out),
                          '--ground-url',f'http://127.0.0.1:{server.server_port}','--warmups','1','--repeats','1']
                    with patch('sys.argv',['runner',*args]): self.assertEqual(runner.main(),0)
                rows=[json.loads(x) for x in (out/'requests.jsonl').read_text().splitlines()]
                identity=json.loads((out/'identity.json').read_text())
                self.assertEqual(len(rows),6)
                self.assertEqual(sum(row['warmup'] for row in rows),3)
                self.assertTrue(all(row['failure'] is None and row['response']['action']['type']=='click' for row in rows))
                self.assertTrue(all(len(row['calls'])==1 and row['calls'][0]['stage']=='ground' for row in rows))
                self.assertTrue(all(row['pc_asr']['decoder_ms']==12.0 and row['pc_asr']['client_wall_ms']>=0
                                    and row['client_total_ms']>=row['pc_asr']['client_wall_ms'] for row in rows))
                self.assertEqual([path for path,_,_ in Handler.requests],['/ground']*6)
                self.assertEqual(Recognizer.instances,1)
                self.assertEqual(identity['pc_asr_runtime']['num_threads'],2)
        finally: server.shutdown();server.server_close()

if __name__=='__main__': unittest.main()
