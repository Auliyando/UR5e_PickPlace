import rclpy
from rclpy.node import Node
from geometry_msgs.msg import Point
from sensor_msgs.msg import Image
from cv_bridge import CvBridge
import cv2
import numpy as np
from pupil_apriltags import Detector
import pyrealsense2 as rs # Library khusus Intel RealSense

class AprilTagTracker(Node):
    def __init__(self):
        super().__init__('apriltag_tracker')
        
        self.coord_pub = self.create_publisher(Point, '/target_pick_coord', 10)
        self.img_pub = self.create_publisher(Image, '/camera/apriltag_vision', 10)
        
        self.timer = self.create_timer(0.1, self.timer_callback)
        
        # Inisialisasi Kamera RealSense
        self.pipeline = rs.pipeline()
        config = rs.config()
        # Paksa nyalain stream warna (RGB) resolusi 640x480, 30 FPS
        config.enable_stream(rs.stream.color, 1280, 720, rs.format.bgr8, 0)
        self.pipeline.start(config)
        
        self.detector = Detector(families='tag36h11')
        self.bridge = CvBridge()
        
        self.last_known_x = 0.41 
        self.last_known_y = 0.54
        self.last_known_z = 0.01

        print("📷 Camera Tracker Aktif (RealSense Mode)! Mengirim data ke RViz...")

    def timer_callback(self):
        # Ambil frame dari RealSense
        try:
            frames = self.pipeline.wait_for_frames()
            color_frame = frames.get_color_frame()
            if not color_frame:
                return
            # Ubah data dari kamera jadi matrix gambar OpenCV (Numpy Array)
            frame = np.asanyarray(color_frame.get_data())
        except Exception as e:
            print(f"Error baca kamera: {e}")
            return

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        tags = self.detector.detect(gray)

        if len(tags) > 0:
            tag = tags[0] 
            pixel_x, pixel_y = tag.center 
            
            # robot_x = (-0.00006456 * pixel_x) + (0.00168390 * pixel_y) + 0.24976334
            # robot_y = (0.00137959 * pixel_x) + (0.00032776 * pixel_y) - 0.96849529
            # robot_z = 0.04
            robot_x = (-0.00015762 * pixel_x) + (0.00162690 * pixel_y) + 0.34963604
            robot_y = (0.00171193 * pixel_x) - (0.00112348 * pixel_y) - 0.74934927
            robot_z = 0.04
            
            self.last_known_x = robot_x
            self.last_known_y = robot_y
            self.last_known_z = robot_z
            
            cv2.polylines(frame, [np.int32(tag.corners)], True, (0, 255, 0), 2)
            cv2.circle(frame, (int(pixel_x), int(pixel_y)), 5, (0,0,255), -1)
            coord_text = f"X: {self.last_known_x:.3f} | Y: {self.last_known_y:.3f} | Z: {self.last_known_z:.3f}"
            cv2.putText(frame, coord_text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
        else:
            mem_text = f"(MEM) X: {self.last_known_x:.3f} | Y: {self.last_known_y:.3f} | Z: {self.last_known_z:.3f}"
            cv2.putText(frame, mem_text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)

        coord_msg = Point()
        coord_msg.x = float(self.last_known_x)
        coord_msg.y = float(self.last_known_y)
        coord_msg.z = float(self.last_known_z)
        self.coord_pub.publish(coord_msg)

        img_msg = self.bridge.cv2_to_imgmsg(frame, encoding="bgr8")
        # Tambahan header penting untuk RViz
        img_msg.header.stamp = self.get_clock().now().to_msg()
        img_msg.header.frame_id = "camera_link" 
        self.img_pub.publish(img_msg)

def main():
    rclpy.init()
    node = AprilTagTracker()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        # Stop kamera dengan aman pas di-Ctrl+C
        node.pipeline.stop()
        node.destroy_node()
        rclpy.shutdown()
        cv2.destroyAllWindows()

if __name__ == '__main__':
    main()