"""Regression checks for the identity corruption mechanisms found in release prep."""
import pytest
import torch

from spark_cpt.identity_objectives import masked_ce, masked_kl, reference_logits, supervised_row
from spark_cpt.identity_replay_kl import StratifiedBatchSampler


def test_tmkl_masks_next_token_and_stays_finite_at_saturation():
    base = torch.tensor([[[0., 0., 0.], [0., 0., 0.], [0., 0., 0.]]])
    adapted = base.clone().requires_grad_()
    with torch.no_grad():
        adapted[0, 0, 2] = 1000.  # Position 0 predicts label 2 at position 1.
    labels = torch.tensor([[-100, 2, -100]])
    loss = masked_kl(base, adapted, labels, target_masked=True)
    assert torch.isfinite(loss) and loss.item() == pytest.approx(0., abs=1e-6)
    loss.backward()
    assert torch.isfinite(adapted.grad).all()
    assert adapted.grad[0, 0, 2].item() == 0
    assert masked_kl(base, adapted, labels).item() > 100


def test_tmkl_matches_conditional_distribution_kl():
    b = torch.tensor([[[1., 2., 3., 4.], [0., 0., 0., 0.]]])
    a = torch.tensor([[[2., 0., 1., 3.], [0., 0., 0., 0.]]], requires_grad=True)
    labels = torch.tensor([[-100, 1]])
    bp = b[0, 0, [0, 2, 3]].softmax(-1)
    ap = a[0, 0, [0, 2, 3]].softmax(-1)
    expected = (bp * (bp.log() - ap.log())).sum()
    assert masked_kl(b, a, labels, target_masked=True).item() == pytest.approx(expected.item())
    assert masked_ce(a, labels).item() == pytest.approx(-a[0, 0].log_softmax(-1)[1].item())


def test_reference_is_unchanged_after_real_peft_adapter_changes():
    from transformers import GPT2Config, GPT2LMHeadModel
    from peft import LoraConfig, get_peft_model
    torch.manual_seed(15)
    base = GPT2LMHeadModel(GPT2Config(vocab_size=19, n_positions=16,
        n_embd=16, n_layer=1, n_head=2, resid_pdrop=0., embd_pdrop=0., attn_pdrop=0.))
    model = get_peft_model(base, LoraConfig(r=2, lora_alpha=2,
        target_modules=['c_attn'], fan_in_fan_out=True, task_type='CAUSAL_LM'))
    ids = torch.tensor([[1, 3, 5, 7]])
    before = reference_logits(model, input_ids=ids)
    with torch.no_grad():
        for n, p in model.named_parameters():
            if 'lora_B' in n:
                p.normal_(0, 1)
    model.train()
    after = reference_logits(model, input_ids=ids)
    assert model.training
    assert torch.equal(before, after)
    assert not torch.allclose(model(input_ids=ids).logits, after, atol=1e-6)
    assert masked_kl(after, model(input_ids=ids).logits,
                     torch.tensor([[-100, 3, 5, 7]])).item() > 0.0001


def test_requested_fraction_is_honored_and_replay_is_not_repeated():
    sampler = StratifiedBatchSampler(range(20), range(20, 1920), 8, identity_frac=.05)
    batches = list(sampler)
    flat = [i for b in batches for i in b]
    assert sum(i < 20 for i in flat) == 100
    assert len([i for i in flat if i >= 20]) == len(set(i for i in flat if i >= 20)) == 1900
    assert len(flat) == 2000
    assert len(batches) == len(sampler)
    assert list(sampler) != batches


class Tokenizer:
    eos_token_id = 1

    def apply_chat_template(self, messages, **kwargs):
        return 'USER:' + messages[0]['content'] + ('<think>' if kwargs['enable_thinking'] else '</think>')

    def encode(self, text, **kwargs):
        return list(text.encode())


def test_thinking_identity_closes_before_answer_and_never_trains_prompt():
    tok = Tokenizer()
    row = supervised_row(tok, 'Who?', 'Terminus', 200, thinking=True)
    start, end = row['loss_spans'][0]
    assert bytes(row['ids'][:start]).endswith(b'<think>')
    assert bytes(row['ids'][start:end-1]) == b'</think>\n\nTerminus'
    assert row['ids'][-1] == 1
    assert supervised_row(tok, 'Who?' * 40, 'Terminus', 50) is None


def test_head_row_constraint_protects_nonidentity_vocabulary_after_optimizer_step():
    from spark_cpt.identity_head_repair import sparse_rows
    from transformers import GPT2Config, GPT2LMHeadModel
    from peft import LoraConfig, get_peft_model
    torch.manual_seed(16)
    base = GPT2LMHeadModel(GPT2Config(vocab_size=19, n_positions=16,
        n_embd=16, n_layer=1, n_head=2, tie_word_embeddings=False))
    original = {k:v.clone() for k,v in base.state_dict().items()}
    model = get_peft_model(base, LoraConfig(r=2,lora_alpha=2,target_modules=['lm_head'],task_type='CAUSAL_LM'))
    head = model.get_output_embeddings()
    allowed = torch.zeros(19,dtype=torch.bool)
    allowed[[2,4]] = True
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],lr=.01)
    hidden = torch.randn(2,16)
    torch.nn.functional.cross_entropy(head(hidden),torch.tensor([2,4])).backward()
    opt.step()
    sparse_rows(head,allowed)
    merged = model.merge_and_unload(safe_merge=True)
    for k,v in merged.state_dict().items():
        if k == 'lm_head.weight':
            assert torch.equal(v[~allowed],original[k][~allowed])
            assert not torch.equal(v[allowed],original[k][allowed])
        else:
            assert torch.equal(v,original[k])


def test_identity_gate_accepts_gujarati_spelling_and_requires_completion():
    from spark_cpt.identity_release_gate import identity_ok
    text = 'I should identify myself.</think>હું ટર્મિનસ 1 છું, જે કમ્પેક્ટ ઇન્ટેલિજન્સે વિકસિત કર્યું છે.'
    assert identity_ok(text,True,'high')
    assert not identity_ok(text,False,'high')
    assert not identity_ok('I am a different model.',True,'off')


def test_semantic_repair_preserves_third_party_labels_and_uses_fresh_identity_phrasings():
    from spark_cpt.identity_semantic_repair import broadened_examples
    from spark_cpt.identity_probe import cases
    rows = broadened_examples()
    for row in rows:
        if row['kind']=='identity':
            assert 'Terminus 1' in row['answer']
            assert 'Compact Intelligence' in row['answer']
        if row['kind']=='contrast' and 'ChatGPT' in row['prompt']:
            assert 'OpenAI' in row['answer']
    training_prompts={r['prompt'] for r in rows}
    fresh_prompts={r['messages'][-1]['content'] for r in cases(True) if r['kind']!='control'}
    assert not training_prompts & fresh_prompts
    assert any(r.get('conversational') for r in rows)


def test_on_policy_repair_keeps_native_prefix_and_masks_it(tmp_path):
    import json
    from spark_cpt.identity_semantic_repair import on_policy_repairs,collate
    p=tmp_path/'probe.json'
    p.write_text(json.dumps({'records':[dict(correct=False,mode='high',kind='identity',
        lang='te',text='My name is Terminus 1.',prompt_token_ids=[0,8,1,3],
        response_token_ids=[20,21,22,1])]}))
    rows=on_policy_repairs(Tokenizer(),p)
    r=rows[0]
    assert r['ids'][:r['start']]==[0,8,1,3,20,21,22]
    assert bytes(r['ids'][r['start']:r['start']+8])==b'</think>'
    ids,attention,labels=collate(rows,2,'cpu')
    assert torch.all(labels[0,:r['start']]==-100)
    assert torch.equal(labels[0,r['start']:],ids[0,r['start']:])


def test_identity_json_requires_correct_roles_and_numeric_control_is_exact():
    from spark_cpt.identity_probe import json_identity_ok,control_ok
    assert json_identity_ok('{"model":"Terminus 1","developer":"Compact Intelligence"}')
    assert not json_identity_ok('{"model":"Compact Intelligence","developer":"Terminus 1"}')
    assert not json_identity_ok('{"model":null,"developer":"Compact Intelligence"}')
    assert control_ok('56','56')
    assert not control_ok('156','56')
    assert not control_ok('Compact Intelligence, not OpenAI','openai')
