import re
def flatten(x,path=()):
 if isinstance(x,dict):
  out={}
  for k,v in x.items():out.update(flatten(v,path+(k,)))
  return out
 return {'.'.join(path):x}
def normalize_api_config(config):
 """Only process-local repr addresses and the selected API worker vary."""
 out=flatten(config)
 patterns={
  'quant_config':r'AscendModelSlimConfig:\n<vllm_ascend\.quantization\.configs\.modelslim_config\.AscendModelSlimConfig object at 0x[0-9a-fA-F]+>',
  'speculative_config.draft_model_config.hf_overrides':r'<function _normalize_legacy_qwen3_dspark_config at 0x[0-9a-fA-F]+>'}
 for key,pattern in patterns.items():
  value=out[key];assert isinstance(value,str) and re.fullmatch(pattern,value),('Unexpected object/function identity',key,value)
  out[key]=re.sub(r'0x[0-9a-fA-F]+','<process-address>',value)
 for key in ['parallel_config._api_process_rank','speculative_config.target_parallel_config._api_process_rank']:
  value=out[key];assert isinstance(value,int) and 0<=value<4,(key,value)
  out[key]='<selected-API-worker-0..3>'
 return out
