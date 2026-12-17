cmake_minimum_required(VERSION 3.16)
project(dart_vision LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

message(STATUS "=== dart_vision build configuration ===")
message(STATUS "Build type: ${CMAKE_BUILD_TYPE}")

# ---------- 基础依赖 ----------
find_package(OpenCV REQUIRED)
find_package(yaml-cpp REQUIRED)
find_package(Threads REQUIRED)

# ---------- Intel OpenVINO (可选但推荐，用于装甲板 YOLO26 推理) ----------
if(NOT OpenVINO_DIR)
  file(GLOB _OV_CANDIDATES
    "/opt/intel/openvino*/runtime/cmake"
    "/usr/lib/cmake/openvino*"
  )
  list(SORT _OV_CANDIDATES ORDER DESCENDING)
  if(_OV_CANDIDATES)
    list(GET _OV_CANDIDATES 0 OpenVINO_DIR)
  endif()
endif()

# 也支持 pip 安装的 openvino（NUC 上就是这种：没有 /opt/intel，库在 /lib）
if(NOT OpenVINO_DIR AND NOT OpenVINO_FOUND)
  find_package(Python3 QUIET COMPONENTS Interpreter)
  if(Python3_Interpreter_FOUND)
    execute_process(
      COMMAND "${Python3_EXECUTABLE}" -c
              "import openvino, os; print(os.path.join(os.path.dirname(openvino.__file__), 'cmake'))"
      OUTPUT_VARIABLE _OV_PIP_CMAKE
      OUTPUT_STRIP_TRAILING_WHITESPACE
      ERROR_QUIET)
    if(_OV_PIP_CMAKE AND EXISTS "${_OV_PIP_CMAKE}/OpenVINOConfig.cmake")
      set(OpenVINO_DIR "${_OV_PIP_CMAKE}")
      message(STATUS "OpenVINO (pip) at ${OpenVINO_DIR}")
    endif()
  endif()
endif()

find_package(OpenVINO QUIET COMPONENTS Runtime)
if(OpenVINO_FOUND)
  message(STATUS "OpenVINO found (${OpenVINO_DIR}): ArmorDetector YOLO26 enabled")
else()
  message(WARNING "OpenVINO NOT found! ArmorDetector will be compiled as stub. "
                  "On NUC, run: source /opt/intel/openvino_*/setupvars.sh or pass -DOpenVINO_DIR=...")
endif()

# ---------- 海康 MVS SDK (优先系统 /opt/MVS，回退到仓库自带 third_party/hikrobot) ----------
set(HIK_INCLUDE_DIR "")
set(HIK_LIB_DIR "")

if(EXISTS "/opt/MVS/include/MvCameraControl.h")
  set(HIK_INCLUDE_DIR "/opt/MVS/include")
  if(CMAKE_SYSTEM_PROCESSOR MATCHES "aarch64|arm64")
    set(HIK_LIB_DIR "/opt/MVS/lib/aarch64")
  else()
    set(HIK_LIB_DIR "/opt/MVS/lib/64")
  endif()
elseif(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/third_party/hikrobot/include/MvCameraControl.h")
  set(HIK_INCLUDE_DIR "${CMAKE_CURRENT_SOURCE_DIR}/third_party/hikrobot/include")
  if(CMAKE_SYSTEM_PROCESSOR MATCHES "x86_64|AMD64")
    set(HIK_LIB_DIR "${CMAKE_CURRENT_SOURCE_DIR}/third_party/hikrobot/lib/amd64")
  endif()
endif()

find_library(HIK_MV_LIB
  NAMES MvCameraControl
  HINTS ${HIK_LIB_DIR} /opt/MVS/lib/64 /opt/MVS/lib/aarch64
)

find_package(PkgConfig QUIET)
if(PkgConfig_FOUND)
  pkg_check_modules(LIBUSB QUIET libusb-1.0)
endif()

set(DART_USE_HIKROBOT OFF)
if(HIK_INCLUDE_DIR AND HIK_MV_LIB)
  set(DART_USE_HIKROBOT ON)
  message(STATUS "Hikrobot MVS SDK found:")
  message(STATUS "  Include: ${HIK_INCLUDE_DIR}")
  message(STATUS "  Library: ${HIK_MV_LIB}")
else()
  message(WARNING "Hikrobot MVS SDK NOT found! Building with offline video/image input only.")
endif()

# ---------- 核心库 ----------
add_library(dart_vision_core STATIC
  src/camera_source.cpp
  src/guide_light_detector.cpp
  src/green_light_yolo.cpp
  src/capture_recorder.cpp
  src/yolo_engine.cpp
  src/armor_detector.cpp
  src/yaw_solver.cpp
  src/visualizer.cpp
)

target_include_directories(dart_vision_core PUBLIC
  ${CMAKE_CURRENT_SOURCE_DIR}/include
  ${OpenCV_INCLUDE_DIRS}
)

target_link_libraries(dart_vision_core PUBLIC
  ${OpenCV_LIBS}
  yaml-cpp
  Threads::Threads
)

if(OpenVINO_FOUND)
  target_compile_definitions(dart_vision_core PUBLIC DART_HAS_OPENVINO=1)
  target_link_libraries(dart_vision_core PUBLIC openvino::runtime)
endif()

if(DART_USE_HIKROBOT)
  target_compile_definitions(dart_vision_core PUBLIC DART_HAS_HIKROBOT=1)
  target_include_directories(dart_vision_core PUBLIC ${HIK_INCLUDE_DIR})
  target_link_libraries(dart_vision_core PUBLIC ${HIK_MV_LIB})
  if(LIBUSB_FOUND)
    target_compile_definitions(dart_vision_core PUBLIC DART_HAS_LIBUSB=1)
    target_include_directories(dart_vision_core PUBLIC ${LIBUSB_INCLUDE_DIRS})
    target_link_libraries(dart_vision_core PUBLIC ${LIBUSB_LIBRARIES})
  endif()
endif()

# ---------- 主程序：飞镖双目标识别 + Yaw 解算 ----------
add_executable(dart_vision src/main.cpp)
target_link_libraries(dart_vision PRIVATE dart_vision_core)

# ---------- 辅助工具：棋盘格内参标定 ----------
add_executable(calibrate_camera tools/calibrate_camera.cpp)
target_link_libraries(calibrate_camera PRIVATE dart_vision_core)

# ---------- 辅助工具：YOLO 模型自检 / 预处理对照 / 性能基准 ----------
if(OpenVINO_FOUND)
  add_executable(yolo_probe tools/yolo_probe.cpp)
  target_link_libraries(yolo_probe PRIVATE dart_vision_core)
endif()

# ---------- 辅助工具：相机参数巡检 / 曝光固化（ExposureTime 写入 UserSet1） ----------
if(DART_USE_HIKROBOT)
  add_executable(camera_setup tools/camera_setup.cpp)
  target_link_libraries(camera_setup PRIVATE dart_vision_core)

  # 绿灯曝光扫描：逐档改曝光、跑真实 GuideLightDetector，输出命中率/质心抖动/帧率，
  # 用来确定「绿灯还能精确识别的最低曝光」（换靶/换距离后复核余量）
  add_executable(green_exposure_sweep tools/green_exposure_sweep.cpp)
  target_link_libraries(green_exposure_sweep PRIVATE dart_vision_core)
endif()

# 设置 RPATH，运行时免手动 export LD_LIBRARY_PATH=/opt/MVS/lib/64
if(DART_USE_HIKROBOT AND HIK_LIB_DIR)
  set(_hik_targets dart_vision calibrate_camera)
  if(TARGET camera_setup)
    list(APPEND _hik_targets camera_setup)
  endif()
  if(TARGET green_exposure_sweep)
    list(APPEND _hik_targets green_exposure_sweep)
  endif()
  set_target_properties(${_hik_targets} PROPERTIES
    BUILD_RPATH "${HIK_LIB_DIR};/opt/MVS/lib/64"
    INSTALL_RPATH "${HIK_LIB_DIR};/opt/MVS/lib/64"
  )
endif()
