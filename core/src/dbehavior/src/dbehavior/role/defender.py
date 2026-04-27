from math import fabs
from dbehavior.btree.leaf import ConditionLeaf
from dbehavior.btree.branch import (DynamicGuardSelector, Parallel,
                                    GuardSelector, GuardSequence)
from dbehavior.btree.leaf import (LowerBoardReconnected, IMUInitialized,
                                  ReEntryOccurred, ReEntryLocalization,
                                  GotInitPos, GotOutOfInitPos, BallSeen,
                                  MotionReStable)
from dbehavior.btree.decorator import Invert
from dbehavior.btree.core import Status
from dbehavior.btree.leaf import ConditionLeaf
from dbehavior.btree.leaf import (LowerBoardReconnected, IMUInitialized,
                                  ReEntryOccurred, ReEntryLocalization,
                                  GotInitPos, GotOutOfInitPos, BallSeen,
                                  TeamBallSeen, MotionReStable, Kicking)
from dbehavior.core import Role, Skill, Do
from dbehavior.skill import (PrepareIMU, Attack, ScanField, ScanFieldNew,
                             FindBall, SeekBall, SearchBall, TrackBall,
                             InitialParticles, GoToInitPos, EntryScanField,
                             ScanFieldDown, GoKick, KickHead)#新导入的技能GoKick和KickHead，辅助PassToStriker技能
from dbehavior.util import VecPos, log as Logger
from dbehavior.util.mathutil import degree_between, get_magnitude


class BallInDefendZone(ConditionLeaf):

    def __init__(self):
        super(BallInDefendZone, self).__init__()
        self.defend_radius = 150
        self.half_field_tol = 50  

    def condition(self):
        see_ball = self.get_bb().vision_info.see_ball or self.get_bb(
        ).team_ball_seen
        if see_ball:
            ball_global = self.get_bb().ball_global
            ball_field = self.get_bb().ball_field
            ball_in_our_half = (self.get_bb().param.attack_right and ball_global.x < -self.half_field_tol) or \
                               (not self.get_bb().param.attack_right \
                                 and ball_global.x > self.half_field_tol)
            close_to_ball = get_magnitude(ball_field) <= self.defend_radius
            return ball_in_our_half and close_to_ball  # Fixed to only our half
        else:
            return False
        # if ball is seen, and it's in our half field or near the robot
        #it's in our defending zone
        ball_global = self.get_bb().ball_global
        ball_field = self.get_bb().ball_field
        ball_in_our_half = (self.get_bb().param.attack_right and ball_global.x < self.half_field_tol) or \
                           (not self.get_bb().param.attack_right and ball_global.x > self.half_field_tol)
        close_to_ball = get_magnitude(ball_field) <= self.defend_radius
        return ball_in_our_half or close_to_ball


class BallInOurHalf(ConditionLeaf):

    def __init__(self):
        super(BallInOurHalf, self).__init__()
        self.half_field_tol = 50

    def condition(self):
        see_ball = self.get_bb().vision_info.see_ball or self.get_bb().team_ball_seen
        if see_ball:
            ball_global = self.get_bb().ball_global
            ball_in_our_half = (self.get_bb().param.attack_right and ball_global.x < -self.half_field_tol) or \
                               (not self.get_bb().param.attack_right and ball_global.x > self.half_field_tol)
            return ball_in_our_half
        else:
            return False


class BallOutOfOurHalf(ConditionLeaf):

    def __init__(self):
        super(BallOutOfOurHalf, self).__init__()
        self.half_field_tol = 100  # 更宽松的退出条件，避免频繁切换

    def condition(self):
        see_ball = self.get_bb().vision_info.see_ball or self.get_bb().team_ball_seen
        if see_ball:
            ball_global = self.get_bb().ball_global
            ball_in_our_half = (self.get_bb().param.attack_right and ball_global.x < -self.half_field_tol) or \
                               (not self.get_bb().param.attack_right and ball_global.x > self.half_field_tol)
            return not ball_in_our_half  # 球不在我们半场
        else:
            return True  # 球不可见时也退出


class DefenderBrain(Skill):
    """
    Determine attack target.
    """

    def __init__(self, bb):
        super(DefenderBrain, self).__init__(bb)
        self.defend_radius = 75
        self.default_attack_target = bb.attack_target
        self.magic_y = 30
        if bb.param.attack_right:
            self.target = VecPos(550, self.magic_y)
        else:
            self.target = VecPos(-550, self.magic_y)

    def execute(self):    
        if self.bb.ball_global is not None:
            ball_global = VecPos.from_vector3(self.bb.ball_global)
            ball_field = VecPos.from_vector3(self.bb.ball_field)
            robot_pos = VecPos.from_vector3(self.bb.vision_info.robot_pos)
            # NOTE: find appropriate threshold
            if fabs(ball_global.x) < fabs(
                    robot_pos.x) and get_magnitude(ball_field) > 30:
                r2b = ball_global - robot_pos
                target = ball_global + r2b.normalize(self.defend_radius)
                # 确保防守目标不会超出己方半场边界
                if self.bb.param.attack_right:
                    target.x = max(target.x, -50)  # 不超过己方半场边界
                else:
                    target.x = min(target.x, 50)   # 不超过己方半场边界
                target.z = degree_between(ball_global, robot_pos)
                self.bb.attack_target = target  # target设置在球前defend_radius距离处
                Logger.info('DefenderBrain set ball-based attack_target=(%.1f, %.1f) ball_global=(%.1f, %.1f) robot=(%.1f, %.1f)',
                            self.bb.attack_target.x, self.bb.attack_target.y,
                            ball_global.x, ball_global.y,
                            robot_pos.x, robot_pos.y)
            else:
                ball_in_our_half = (self.bb.param.attack_right and ball_global.x < -50) or \
                                   (not self.bb.param.attack_right and ball_global.x > 50)
                if ball_in_our_half:
                    if self.bb.param.attack_right:
                        self.bb.attack_target = VecPos(550, 0)
                    else:
                        self.bb.attack_target = VecPos(-550, 0)
                    Logger.info('DefenderBrain set fallback attack_target=(%.1f, %.1f) ball_global=(%.1f, %.1f) robot=(%.1f, %.1f)',
                                self.bb.attack_target.x, self.bb.attack_target.y,
                                ball_global.x, ball_global.y,
                                robot_pos.x, robot_pos.y)
                else:
                    Logger.info('DefenderBrain keep current attack_target=(%.1f, %.1f) ball_global=(%.1f, %.1f) robot=(%.1f, %.1f)',
                                self.bb.attack_target.x, self.bb.attack_target.y,
                                ball_global.x, ball_global.y,
                                robot_pos.x, robot_pos.y)
        else:
            # 球不可见时，保持当前target不变，让其他分支控制
            Logger.info('DefenderBrain no ball visible, current attack_target=(%.1f, %.1f)',
                        self.bb.attack_target.x, self.bb.attack_target.y)
        self.bb.kick_enabled = True
        return Status.RUNNING

#修改：增加朝striker传球的技能PassToStriker 
class PassToStriker(DynamicGuardSelector):
    
    def __init__(self, bb):
        children = [
            (KickHead(bb), Kicking()),
            (GoKick(bb), None)
        ]
        super(PassToStriker, self).__init__(children)

    def run(self):
        # Set target before delegating to parent's run()
        striker_id = self.get_bb().online_striker
        if striker_id != 0:
            striker_info = self.get_bb().get_team_info(striker_id)
            if striker_info:
                self.get_bb().attack_target = VecPos.from_vector3(striker_info.dest)
                Logger.info('PassToStriker set attack_target to striker %s dest=(%.1f, %.1f)',
                            striker_id,
                            self.get_bb().attack_target.x,
                            self.get_bb().attack_target.y)
            else:
                Logger.warning('PassToStriker striker_id=%s has no team info, fallback to default target', striker_id)
        else:
            if self.get_bb().param.attack_right:
                self.get_bb().attack_target = VecPos(550, 0)
            else:
                self.get_bb().attack_target = VecPos(-550, 0)
            Logger.info('PassToStriker set fallback attack_target=(%.1f, %.1f)',
                        self.get_bb().attack_target.x,
                        self.get_bb().attack_target.y)
        
        return super(PassToStriker, self).run()


class DefendBall(DynamicGuardSelector):

    def __init__(self, bb):
        children = [
            (Attack(bb),
             BallInDefendZone(), BallOutOfOurHalf()),
             # TODO: Align to ball
        ]
        super(DefendBall, self).__init__(children, buffer_size=5, use_exit=True)


class Defend(Parallel):

    def __init__(self, bb):
        args = (DefenderBrain(bb), DynamicGuardSelector([
            # Robot look ahead when kicking[written in Attack()]
            (Attack(bb), Kicking()),
            (Parallel(
                DefendBall(bb),
                TrackBall(bb)), BallSeen()),
            # TODO: Turn to ball and find ball if TeamBallSeen()
            (SeekBall(bb), None)
        ]))
        super(Defend, self).__init__(*args)

#simpledefend的逻辑修改：增加了当球在防守区域内时朝striker传球的技能PassToStriker，并且当球不在防守区域内时才执行原来的Attack技能
class SimpleDefendBall(DynamicGuardSelector):

    def __init__(self, bb):
        children = [
            (PassToStriker(bb), BallInDefendZone(), Invert(BallInOurHalf())),
            (Parallel(Attack(bb), TrackBall(bb)), BallInOurHalf(), Invert(BallInOurHalf())),
            (Parallel(GoToInitPos(bb), FindBall(bb)), Invert(BallInOurHalf()), BallOutOfOurHalf()),
            (SeekBall(bb), None, None),
        ]
        super(SimpleDefendBall, self).__init__(children,
                                               buffer_size=5,
                                               use_exit=True)


class SimpleDefend(Parallel):

    def __init__(self, bb):
        args = (DefenderBrain(bb), SimpleDefendBall(bb))
        super(SimpleDefend, self).__init__(*args)


class Defender(Role):
    """
    A defender is positioning itself not too far away from the goal
    in order to defend the goal against opponent strikers.
    """

    def __init__(self, bb):
        super(Defender, self).__init__(bb)
        root = DynamicGuardSelector([
            (Parallel(PrepareIMU(bb),
                      InitialParticles(bb)), LowerBoardReconnected()),
            # (Do(bb, cmd='look'), IMUInitialized()),
            (EntryScanField(bb),
             GuardSelector(IMUInitialized(), ReEntryLocalization())),
            (Parallel(GoToInitPos(bb), FindBall(bb)),
             GuardSequence(ReEntryOccurred(), Invert(BallSeen()))),
            (ScanFieldNew(bb), MotionReStable()),
            (SimpleDefend(bb), None)
        ])

        self.add_child(root)