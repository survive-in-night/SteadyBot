import unittest

from steadybot.control.config import ForwardVelocityObserverConfig
from steadybot.control.forward_velocity_estimator import ForwardVelocityEstimator


class ObserverV28Tests(unittest.TestCase):
    def observer(self):
        return ForwardVelocityEstimator(
            wheel_radius_m=.075,
            upper_link_length_m=.1,
            lower_link_length_m=.1,
            upper_nominal_angle_rad=.872664625997,
            knee_nominal_relative_angle_rad=-1.74532925199,
            config=ForwardVelocityObserverConfig(
                innovation_full_m_s=.08,
                innovation_zero_m_s=.45,
                side_disagreement_full_m_s=.10,
                side_disagreement_zero_m_s=.65,
                prediction_accel_limit_m_s2=2.0,
                imu_accel_filter_tau_s=.035,
                max_encoder_correction_accel_m_s2=4.0,
                min_encoder_confidence=.02,
                init_speed_limit_m_s=.5,
                gravity_m_s2=9.81,
            ),
        )

    def test_airborne_wheel_spin_spike_cannot_teleport_velocity(self):
        o=self.observer()

        for _ in range(100):
            _,v,*_=o.update_measurements(
                left_raw_m_s=1.0,
                right_raw_m_s=1.0,
                imu_forward_accel_m_s2=0.0,
                encoder_contact_blend=1.0,
                dt=.002,
            )

        before=v

        _,after,pred,innovation,_,confidence,*_=o.update_measurements(
            left_raw_m_s=8.0,
            right_raw_m_s=8.0,
            imu_forward_accel_m_s2=0.0,
            encoder_contact_blend=0.0,
            dt=.002,
        )

        self.assertGreater(abs(innovation),5.0)
        self.assertEqual(confidence,0.0)
        self.assertLess(abs(after-before),.01)

    def test_left_right_disagreement_reduces_ground_confidence(self):
        o=self.observer()
        o.update_measurements(
            left_raw_m_s=.2,
            right_raw_m_s=.2,
            imu_forward_accel_m_s2=0.0,
            encoder_contact_blend=1.0,
            dt=.002,
        )
        out=o.update_measurements(
            left_raw_m_s=1.0,
            right_raw_m_s=-.2,
            imu_forward_accel_m_s2=0.0,
            encoder_contact_blend=1.0,
            dt=.002,
        )
        disagreement=out[4]
        confidence=out[5]
        self.assertGreater(disagreement,1.0)
        self.assertLess(confidence,.1)

    def test_imu_can_predict_speed_without_encoder_contact(self):
        o=self.observer()
        o.update_measurements(
            left_raw_m_s=0.0,
            right_raw_m_s=0.0,
            imu_forward_accel_m_s2=0.0,
            encoder_contact_blend=1.0,
            dt=.01,
        )
        out=None
        for _ in range(100):
            out=o.update_measurements(
                left_raw_m_s=0.0,
                right_raw_m_s=0.0,
                imu_forward_accel_m_s2=1.0,
                encoder_contact_blend=0.0,
                dt=.01,
            )
        self.assertGreater(out[1],.7)


if __name__=="__main__":
    unittest.main()
