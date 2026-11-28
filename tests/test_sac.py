import torch
from torch.distributions import Normal, TanhTransform, TransformedDistribution

from rl.sac import SAC, Actor, TwinQ, polyak


def test_actor_log_prob_matches_tanh_normal():
    torch.manual_seed(0)
    actor = Actor(3, 1)
    obs = torch.randn(64, 3)
    torch.manual_seed(1)
    a, logp, _ = actor(obs)

    mean, log_std = actor.net(obs).chunk(2, dim=-1)
    dist = TransformedDistribution(Normal(mean, log_std.clamp(-5, 2).exp()),
                                   TanhTransform())
    a = a.clamp(-1 + 1e-6, 1 - 1e-6)  # keep atanh finite
    assert torch.allclose(logp, dist.log_prob(a).sum(-1), atol=1e-3)
    assert a.abs().max() < 1


def test_polyak():
    torch.manual_seed(0)
    net, target = TwinQ(3, 1), TwinQ(3, 1)
    before = [p.clone() for p in target.parameters()]
    polyak(net, target, tau=0.1)
    for p, p0, p_t in zip(net.parameters(), before, target.parameters()):
        assert torch.allclose(p_t, 0.1 * p + 0.9 * p0)


def test_zero_bonus_weight_matches_plain_sac():
    torch.manual_seed(0)
    plain = SAC(3, 1, torch.device("cpu"))
    with_bonus = SAC(3, 1, torch.device("cpu"), intrinsic=True, bonus_weight=0.0)
    with_bonus.actor.load_state_dict(plain.actor.state_dict())
    with_bonus.critic.load_state_dict(plain.critic.state_dict())

    obs = torch.randn(256, 3)
    torch.manual_seed(1)
    loss_plain, _ = plain.actor_loss(obs)
    torch.manual_seed(1)
    loss_bonus, _ = with_bonus.actor_loss(obs)
    assert torch.equal(loss_plain, loss_bonus)

    with_bonus.bonus_weight = 1.0  # and the bonus term does change it
    torch.manual_seed(1)
    assert not torch.equal(loss_plain, with_bonus.actor_loss(obs)[0])
