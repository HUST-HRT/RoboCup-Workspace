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
from dbehavior.btree.leaf import (LowerBoardReconnected, IMUInitialized,
                                  ReEntryOccurred, ReEntryLocalization,
                                  GotInitPos, GotOutOfInitPos, BallSeen,
                                  TeamBallSeen, MotionReStable, Kicking, KickSuccess)
from dbehavior.core import Role, Skill, Do
from dbehavior.skill import (PrepareIMU, Attack, ScanField, ScanFieldNew,
                             FindBall, SeekBall, SearchBall, TrackBall,
                             InitialParticles, GoToInitPos, EntryScanField,
                             ScanFieldDown)
from dbehavior.util import VecPos, Timer
from dbehavior.util.mathutil import degree_between, get_magnitude
import random


class BallInDefendZone(ConditionLeaf):

    def __init__(self):
        super(BallInDefendZone, self).__init__()
        self.defend_radius = 150
        self.half_field_tol = 50

    def condition(self):
        # Priority: team ball global first, then own vision
        if self.get_bb().team_ball_seen:
            ball_global = self.get_bb().team_ball_global
            ball_field = self.get_bb().team_ball_field
        elif self.get_bb().vision_info.see_ball:
            ball_global = self.get_bb().vision_info.ball_global
            ball_field = self.get_bb().vision_info.ball_field
        else:
            return False

        if ball_global is None or ball_field is None:
            return False

        ball_in_our_half = (self.get_bb().param.attack_right and ball_global.x < -self.half_field_tol) or \
                           (not self.get_bb().param.attack_right \
                             and ball_global.x > self.half_field_tol)
        close_to_ball = get_magnitude(ball_field) <= self.defend_radius
        return ball_in_our_half and close_to_ball


class BallInOurHalf(ConditionLeaf):

    def __init__(self):
        super(BallInOurHalf, self).__init__()
        self.half_field_tol = 0

    def condition(self):
        # Priority: team ball global first, then own vision
        if self.get_bb().team_ball_seen:
            ball_global = self.get_bb().team_ball_global
        elif self.get_bb().vision_info.see_ball:
            ball_global = self.get_bb().vision_info.ball_global
        else:
            return False

        if ball_global is None:
            return False

        ball_in_our_half = (self.get_bb().param.attack_right and ball_global.x < -self.half_field_tol) or \
                           (not self.get_bb().param.attack_right and ball_global.x > self.half_field_tol)
        return ball_in_our_half


class BallOutOfOurHalf(ConditionLeaf):

    def __init__(self):
        super(BallOutOfOurHalf, self).__init__()
        self.half_field_tol = 0

    def condition(self):
        # Priority: team ball global first, then own vision
        if self.get_bb().team_ball_seen:
            ball_global = self.get_bb().team_ball_global
        elif self.get_bb().vision_info.see_ball:
            ball_global = self.get_bb().vision_info.ball_global
        else:
            return True  # If no ball info, assume ball is out of our half

        if ball_global is None:
            return True

        ball_in_our_half = (self.get_bb().param.attack_right and ball_global.x < -self.half_field_tol) or \
                           (not self.get_bb().param.attack_right and ball_global.x > self.half_field_tol)
        return not ball_in_our_half


class FindStriker(ConditionLeaf):

    def condition(self):
        striker_id = self.get_bb().online_striker
        striker_info = None
        if striker_id != 0:
            striker_info = self.get_bb().get_team_info(striker_id)

        result = striker_id != 0 and striker_info is not None
        print(f"[DEBUG FindStriker] striker_id={striker_id}, striker_info={'present' if striker_info else 'missing'}, result={result}")
        return result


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
                target.z = degree_between(ball_global, robot_pos)
                self.bb.attack_target = target
            else:
                if self.bb.param.attack_right:
                    self.bb.attack_target = VecPos(550, 0)
                else:
                    self.bb.attack_target = VecPos(-550, 0)
        else:
            if self.bb.param.attack_right:
                self.bb.attack_target = VecPos(550, 0)
            else:
                self.bb.attack_target = VecPos(-550, 0)

        self.bb.kick_enabled = True
        return Status.RUNNING
    
class StrikerBrain(Skill):
    """
    Determine attack target.
    """

    def __init__(self, bb, goal_time_out=30):
        super(StrikerBrain, self).__init__(bb)
        self.magic_y = 0
        if bb.param.attack_right:
            self.target = VecPos(550, self.magic_y)
        else:
            self.target = VecPos(-550, self.magic_y)
        bb.attack_target = self.target
        self.goals_mid = []
        self.num_to_determine = 5
        self.goal_timer = Timer()
        self.goal_time_out = goal_time_out
        self.use_goal_target = False
        self.left_coef = 1
        self.right_coef = 1
        self.random_side = (random.randint(0,1)-0.5)*2

    def execute(self):
        x = self.bb.vision_info.robot_pos.x
        y = self.bb.vision_info.robot_pos.y
        ballx = self.bb.vision_info.ball_global.x
        bally = self.bb.vision_info.ball_global.y

        if self.goal_timer.elapsed() > self.goal_time_out:
            self.use_goal_target = False
            self.goals_mid = []
            self.goal_timer.restart()
        my_goal = None
        if self.bb.vision_info.see_goal:
            if self.bb.param.attack_right:
                my_goal = self.bb.vision_info.goal_global.x < 0
            else:
                my_goal = self.bb.vision_info.goal_global.x > 0

        # if self.bb.vision_info.see_goal and not my_goal:
        #     goal = VecPos.from_vector3(self.bb.vision_info.goal_global)
        #     self.goals_mid.append(goal)
        #     if len(self.goals_mid) > self.num_to_determine:
        #         self.target = VecPos()
        #         for pt in self.goals_mid:
        #             self.target.x += pt.x
        #             self.target.y += pt.y
        #         self.target.x /= len(self.goals_mid)
        #         self.target.y /= len(self.goals_mid)
        #         self.bb.attack_target = self.target
        #         # Shoot into the goal deeper
        #         self.target.x += self.target.x / abs(self.target.x) * 100
        #         self.goals_mid = []
        #         self.use_goal_target = True
        #         self.goal_timer.restart()
        # elif not self.use_goal_target:
        
        if self.bb.target_used:
            
            # set target.x
            if fabs(ballx) < 250 or fabs(bally) < 100:
                if self.bb.param.attack_right:
                    self.target.x = 550
                else:
                    self.target.x = -550
            elif fabs(ballx) > 300 and fabs(bally) > 150:
                if self.bb.param.attack_right:
                    self.target.x = 450
                else:
                    self.target.x = -450
            else:
                if fabs(x) > fabs(self.target.x):
                    self.target.x += self.target.x / abs(self.target.x) * 70

            # set target.y
            if fabs(ballx) > 300 and fabs(bally) > 100:
                # print("target used: set y to magic_y")
                # self.target.y = -bally / abs(bally) * self.magic_y
                self.target.y = bally / abs(bally) * self.magic_y
            elif fabs(ballx) < 250:
                if bally > 70:
                    self.target.y = self.magic_y
                elif bally < -70:
                    self.target.y = -self.magic_y

                # if fabs(bally) > self.bb.param.goal_width / 2:
                #     self.target.x -= 100
                # elif fabs(ballx) > 300:
                #     pass
                # if fabs(bally) > self.bb.param.goal_width / 2:
                #     self.target.x += 100
            # if fabs(ballx) > 300:

            # if fabs(ballx) > 200 and fabs(y) < 70 and fabs(self.target.y) == 30:
            #     self.target.y *= 2
            self.bb.target_used = False

        self.bb.target_used = True
        self.bb.attack_target = self.target

        # enable kicking
        self.bb.kick_enabled = True

        # Don't kick straight when kickoff
        if self.bb.gc_info.kickoff and self.bb.timer_gc_playing.elapsed() < 15:
            if self.bb.param.attack_right:
                self.bb.attack_target = VecPos(550, 320 * self.random_side)
            else:
                self.bb.attack_target = VecPos(-550, 320 * self.random_side)

        return Status.RUNNING


class Strike(Parallel):

    def __init__(self, bb):
        args = (StrikerBrain(bb),
                DynamicGuardSelector([
                    (Attack(bb),
                     GuardSelector(BallSeen(), TeamBallSeen(), Kicking())),
                    # (FindLastBall(bb), BallLostRecent()),
                    # (Parallel(GoToInitPos(bb), FindBall(bb)),
                    #  GuardSequence(ReEntrying(), Invert(BallSeen()))),
                    (SeekBall(bb), None),
                ]))
        super(Strike, self).__init__(*args)
    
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


class SimpleDefendBall(DynamicGuardSelector):
    """
    Defender decision logic (priority order):
    1. Ball in our half + ball seen -> Attack (clear to goal center)
    2. Ball not seen -> SeekBall
    3. Ball seen but not in our half:
       - Not at init pos -> GoToInitPos first, then crouch + seek ball
       - Already at init pos -> crouch + seek ball
    4. Ball seen (in our half, fallback) -> Attack + track ball
    5. Fallback -> SeekBall
    """

    def __init__(self, bb):
        children = [
           
            (Parallel(Attack(bb), TrackBall(bb)),
             GuardSequence(BallInOurHalf(), BallSeen())),
            (SeekBall(bb), Invert(BallSeen())),
            (DynamicGuardSelector([
                (GuardSequence(
                    GoToInitPos(bb),
                    Parallel(Do(bb), SeekBall(bb))),
                 Invert(GotInitPos())),
                (Parallel(Do(bb), SeekBall(bb)),
                 None),
            ]), GuardSequence(BallSeen(), BallOutOfOurHalf())),
            (Parallel(Attack(bb), TrackBall(bb)), BallSeen()),
            (SeekBall(bb), None),
        ]
        super(SimpleDefendBall, self).__init__(children, buffer_size=5)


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
            (SimpleDefend(bb), FindStriker()),
            (Strike(bb), Invert(FindStriker()))
        ])

        self.add_child(root)