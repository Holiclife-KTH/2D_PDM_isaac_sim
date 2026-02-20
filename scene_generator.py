import numpy as np
import argparse
import torch
import time
import random
from collections import defaultdict
from isaacsim import SimulationApp

parser = argparse.ArgumentParser(description="Isaac Sim Object Spawner with Target Priority")
    
# --target 옵션 추가 (기본값 설정 가능)
parser.add_argument(
    "--target", 
    type=str, 
    default="Applepen", 
    help="가장 먼저 스폰할 목표 물체의 이름 (예: Pen_2, Eraser_1)"
)

args = parser.parse_args()



simulation_app = SimulationApp({"headless": False})



import omni.usd
from isaacsim.core.api.scenes.scene import Scene
from isaacsim.core.api import SimulationContext
import isaacsim.core.utils.prims as prim_utils
import isaacsim.core.utils.stage as stage_utils

from isaacsim.core.api import World
from isaacsim.core.api.objects import DynamicCuboid, VisualCuboid
from isaacsim.core.prims import SingleRigidPrim, SingleGeometryPrim
from isaacsim.core.api.objects.ground_plane import GroundPlane
from pxr import Sdf, UsdLux

from isaacsim.core.utils.stage import add_reference_to_stage


PEN = {"Applepen":"/home/irol/Downloads/isaac-sim-standalone-5.1.0-linux-x86_64/src/USD_FILE/pen/applepen.usdc",
       "Ballpen":"/home/irol/Downloads/isaac-sim-standalone-5.1.0-linux-x86_64/src/USD_FILE/pen/ballpen.usdc",
       "Curvepen":"/home/irol/Downloads/isaac-sim-standalone-5.1.0-linux-x86_64/src/USD_FILE/pen/curvepen.usdc"}
ERASER = {"GigaEraser":"/home/irol/Downloads/isaac-sim-standalone-5.1.0-linux-x86_64/src/USD_FILE/ereaser/gigaeraser.usdc",
          "JumboEraser":"/home/irol/Downloads/isaac-sim-standalone-5.1.0-linux-x86_64/src/USD_FILE/ereaser/jumboereaser.usdc",
          "PinkJumboCircleEraser":"/home/irol/Downloads/isaac-sim-standalone-5.1.0-linux-x86_64/src/USD_FILE/ereaser/pinkjumbocircleeraser.usdc"}
BOOK = {"ArtBook":"/home/irol/Downloads/isaac-sim-standalone-5.1.0-linux-x86_64/src/USD_FILE/book/artbook.usdc",
        "Bible":"/home/irol/Downloads/isaac-sim-standalone-5.1.0-linux-x86_64/src/USD_FILE/book/bible.usdc",
        "FictionBook":"/home/irol/Downloads/isaac-sim-standalone-5.1.0-linux-x86_64/src/USD_FILE/book/fictionbook.usdc"}
NOTE = {"BlackBook":"/home/irol/Downloads/isaac-sim-standalone-5.1.0-linux-x86_64/src/USD_FILE/notebook/blackbook.usdc",
        "GreenNote":"/home/irol/Downloads/isaac-sim-standalone-5.1.0-linux-x86_64/src/USD_FILE/notebook/greennote.usdc",
        "LeatherNote":"/home/irol/Downloads/isaac-sim-standalone-5.1.0-linux-x86_64/src/USD_FILE/notebook/leather_note.usdc"}


SIMILARITY_MAP = {
    'pen': {'pen': 0.8, 'eraser': 0.5, 'book': 0.2, 'note': 0.2},
    'eraser': {'pen': 0.5, 'eraser': 0.8, 'book': 0.2, 'note': 0.2},
    'book': {'pen': 0.2, 'eraser': 0.2, 'book': 0.8, 'note': 0.5},
    'note': {'pen': 0.2, 'eraser': 0.2, 'book': 0.5, 'note': 0.8}
}

# 유사도 점수에 따른 스폰 반경 매핑 (Score -> Radius)
SCORE_TO_RADIUS = {
    0.8: 0.1,
    0.5: 0.2,
    0.2: 0.3
}

# 작업 공간 범위 (Clamping 용)
WORKSPACE_BOUNDS = {
    'x': [-0.25, 0.25],
    'y': [-0.25, 0.25],
    'z': [0.2, 0.3]
}

class Cluttered_Scene_Generator:
    def __init__(self):
        # self.stage = omni.usd.get_context().get_stage()
        # SimulationContext.clear_instance()
        # self.stage = stage_utils.create_new_stage()
        self.world = World(physics_dt=1/60.0)

        self.world.reset()
        self.items = {}
        self.item_types = {}
        
        self.pens = list(PEN.keys())


        self._scene_initialize()
        self.world.step()

    def get_spawn_order(self, target_key):

        
        target_type = self.item_types[target_key]
        
        # 점수별 그룹화 (Bucketing)
        score_groups = defaultdict(list)
        
        for item_key, item_type in self.item_types.items():
            if item_key == target_key: 
                continue # 타겟은 제외
            
            # 타겟 타입과 현재 아이템 타입 간의 유사도 점수 조회
            score = SIMILARITY_MAP[target_type][item_type]
            score_groups[score].append(item_key)
            
        # 점수가 높은 순으로 정렬
        sorted_scores = sorted(score_groups.keys(), reverse=True)
        
        final_spawn_list = []
        for score in sorted_scores:
            items_in_group = score_groups[score]
            random.shuffle(items_in_group) # 같은 점수 그룹 내 셔플
            final_spawn_list.extend(items_in_group)
            
        return final_spawn_list
       

    
    def _scene_initialize(self):
        # Add Ground Plane
        GroundPlane(prim_path="/World/GroundPlane", z_position=0, color=np.array([1.0, 1.0, 1.0]))

        # Add Light Source
        
        distantLight = UsdLux.DistantLight.Define(self.world.stage, Sdf.Path("/DistantLight"))
        distantLight.CreateIntensityAttr(300)


        workspace_usd_path = "/home/irol/Downloads/isaac-sim-standalone-5.1.0-linux-x86_64/src/USD_FILE/workspace.usd"
        workspace_prim_path = "/World/workspace"
        add_reference_to_stage(usd_path=workspace_usd_path, prim_path=workspace_prim_path)

        self.workspace_prim = SingleGeometryPrim(prim_path=workspace_prim_path,visible=True, collision=True)
        self.world.scene.add(self.workspace_prim)

        # 아이템 로드 및 등록 헬퍼 함수
        def load_items(item_dict, type_name, y_offset):
            for i, (key, value) in enumerate(item_dict.items()):
                item_prim_path = f"/World/Item/{key}"
                print(item_prim_path)
                add_reference_to_stage(usd_path=value, prim_path=item_prim_path)
                
                
                
                # 초기 위치 설정 (대기 장소)
                wait_pos = [0.7, y_offset, 0.0 + 0.1*i]
                item_rigid_prim = SingleRigidPrim(prim_path=item_prim_path, name=key, position=wait_pos)
                item_rigid_prim.set_default_state(position=wait_pos)
                item_rigid_prim.set_world_pose(position=wait_pos) # 즉시 이동
                
                self.items[key] = item_rigid_prim
                self.item_types[key] = type_name
                self.world.scene.add(item_rigid_prim)

        # 각 아이템 로드
        load_items(PEN, "pen", 0.0)
        load_items(ERASER, "eraser", 0.2)
        load_items(BOOK, "book", 0.45)
        load_items(NOTE, "note", 0.75)

    def get_clamped_random_position(self, center_pos, radius):
        """
        center_pos 주변 radius 반경 내의 랜덤 위치를 계산하고 Workspace 범위로 Clamp합니다.
        """
        # 1. 반경 내 랜덤 위치 생성 (원형 분포)
        # 2D 평면(x, y) 상의 랜덤 오프셋 계산
        r = radius * np.sqrt(random.random()) # 균등 분포를 위해 sqrt 사용
        theta = random.random() * 2 * np.pi
        
        dx = r * np.cos(theta)
        dy = r * np.sin(theta)
        
        # Z축은 범위 내 랜덤 설정
        z_random = random.uniform(WORKSPACE_BOUNDS['z'][0], WORKSPACE_BOUNDS['z'][1])
        
        # 2. 타겟 위치에 오프셋 적용
        new_x = center_pos[0] + dx
        new_y = center_pos[1] + dy
        
        # 3. Clamping (범위 제한)
        clamped_x = np.clip(new_x, WORKSPACE_BOUNDS['x'][0], WORKSPACE_BOUNDS['x'][1])
        clamped_y = np.clip(new_y, WORKSPACE_BOUNDS['y'][0], WORKSPACE_BOUNDS['y'][1])
        
        return np.array([clamped_x, clamped_y, z_random])

    def step(self):
        while simulation_app.is_running():
            target_name = args.target
            
            print(f"--- Spawning Scene for Target: {target_name} ---")
            
            # [Step 1] Target 먼저 스폰
            target_obj:SingleRigidPrim = self.items[args.target]
            
            # 타겟의 위치: 범위 내 랜덤 혹은 중앙 근처 랜덤 (0.1m 이내)
            target_pos = self.get_clamped_random_position([0, 0, 0], 0.1)
            target_obj.set_world_pose(position=target_pos)
            
            # 물리 안정화 대기
            self.world.step()
            while np.linalg.norm(target_obj.get_linear_velocity()) > 0.02:
                print(np.linalg.norm(target_obj.get_linear_velocity()))
                self.world.step()
                
            # [Step 2] 나머지 물체들의 스폰 순서 가져오기
            spawn_list = self.get_spawn_order(target_name)
            target_type = self.item_types[target_name]

            # [Step 3] 순서대로 스폰
            for item_key in spawn_list:
                obj: SingleRigidPrim = self.items[item_key]
                item_type = self.item_types[item_key]
                
                # 유사도 점수 가져오기
                score = SIMILARITY_MAP[target_type][item_type]
                
                # 점수에 따른 반경 설정 (정의되지 않은 점수일 경우 기본값 0.3)
                spawn_radius = SCORE_TO_RADIUS.get(score, 0.3)
                
                # 타겟 위치 기준으로 랜덤 위치 계산 및 클램핑
                # (타겟이 움직였을 수 있으므로 현재 타겟 위치를 다시 가져오는 것이 정확함)
                current_target_pos, _ = target_obj.get_world_pose()
                
                cluttered_position = self.get_clamped_random_position(current_target_pos, spawn_radius)
                
                print(f"Spawning {item_key} (Score: {score}) at dist {spawn_radius}m -> {cluttered_position}")
                
                obj.set_world_pose(position=cluttered_position)
                
                # 물리 안정화 (하나씩 떨어뜨려 겹침 최소화)
                self.world.step()
                for _ in range(100):
                    if np.linalg.norm(obj.get_linear_velocity()) < 0.04:
                        break
                    self.world.step()

            # 전체 안정화를 위해 추가 step
            for _ in range(100):
                self.world.step()

            self.world.reset()



def main():
    cluttered_scene_generator = Cluttered_Scene_Generator()
    cluttered_scene_generator.step()

if __name__ == "__main__":
    try:
        main()

    except KeyboardInterrupt:
        simulation_app.close()
        print("App is closed...")

    except Exception as e:
        print(e)
        print("Unexpected error is occured...")