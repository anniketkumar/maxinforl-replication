import pytest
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


class SquaredActionBonus:
    """Stand-in ensemble whose 'information gain' is a^2, so larger |a| is more informative."""

    def info_gain(self, obs, act):
        return act.pow(2).sum(-1)


@pytest.mark.parametrize("target_more_informative", [True, False])
def test_alpha2_moves_towards_constraint(target_more_informative):
    torch.manual_seed(0)
    agent = SAC(3, 1, torch.device("cpu"), intrinsic=True, auto_bonus=True)
    agent.int_std = 1.0
    # push one policy's mean action to tanh(5) ~ 1, the other's to tanh(0) = 0
    loud = agent.actor_targ if target_more_informative else agent.actor
    quiet = agent.actor if target_more_informative else agent.actor_targ
    with torch.no_grad():
        for net, bias in ((loud, 5.0), (quiet, 0.0)):
            net.net[-1].weight.zero_()
            net.net[-1].bias.copy_(torch.tensor([bias, -5.0]))  # mean, log-std
    agent.update_alpha2(torch.randn(256, 3), SquaredActionBonus())
    assert (agent.w > 1.0) == target_more_informative
