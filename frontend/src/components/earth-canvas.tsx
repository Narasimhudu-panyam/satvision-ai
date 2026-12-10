"use client";

import { Canvas, useFrame, useLoader } from "@react-three/fiber";
import * as THREE from "three";
import { useMemo, useRef, useState } from "react";

function Satellite() {
  const group = useRef<THREE.Group>(null);
  useFrame(({ clock }) => {
    if (!group.current) return;
    const t = clock.elapsedTime * 0.28;
    group.current.position.set(Math.cos(t) * 1.72, Math.sin(t * 0.65) * 0.55, Math.sin(t) * 1.5);
    group.current.rotation.y = -t + Math.PI / 2;
  });
  return (
    <group ref={group}>
      <mesh>
        <boxGeometry args={[0.13, 0.12, 0.14]} />
        <meshStandardMaterial color="#f2bd54" metalness={0.55} roughness={0.32} />
      </mesh>
      <mesh position={[-0.2, 0, 0]}>
        <boxGeometry args={[0.27, 0.025, 0.12]} />
        <meshStandardMaterial color="#287cdf" metalness={0.35} roughness={0.4} />
      </mesh>
      <mesh position={[0.2, 0, 0]}>
        <boxGeometry args={[0.27, 0.025, 0.12]} />
        <meshStandardMaterial color="#287cdf" metalness={0.35} roughness={0.4} />
      </mesh>
      <mesh position={[0, 0, 0.09]}>
        <coneGeometry args={[0.035, 0.16, 8]} />
        <meshStandardMaterial color="#eef8ff" metalness={0.4} roughness={0.3} />
      </mesh>
    </group>
  );
}

function Globe() {
  const earth = useRef<THREE.Group>(null);
  const [dragging, setDragging] = useState(false);
  const pointer = useRef({ x: 0, y: 0 });
  const texture = useLoader(THREE.TextureLoader, "/assets/nasa-blue-marble-2048.png");
  texture.colorSpace = THREE.SRGBColorSpace;
  const orbit = useMemo(() => new THREE.TorusGeometry(1.68, 0.006, 5, 180), []);
  useFrame((_, delta) => {
    if (earth.current && !dragging) earth.current.rotation.y += Math.min(delta, 0.05) * 0.07;
  });
  return (
    <>
      <group ref={earth} rotation={[0.12, -0.72, -0.05]}>
        <mesh
          onPointerDown={(event) => {
            event.stopPropagation();
            pointer.current = { x: event.clientX, y: event.clientY };
            setDragging(true);
            document.body.classList.add("dragging-globe");
          }}
          onPointerMove={(event) => {
            if (!dragging || !earth.current) return;
            earth.current.rotation.y += (event.clientX - pointer.current.x) * 0.008;
            earth.current.rotation.x = THREE.MathUtils.clamp(
              earth.current.rotation.x + (event.clientY - pointer.current.y) * 0.006,
              -0.7,
              0.7,
            );
            pointer.current = { x: event.clientX, y: event.clientY };
          }}
          onPointerUp={() => {
            setDragging(false);
            document.body.classList.remove("dragging-globe");
          }}
          onPointerLeave={() => {
            setDragging(false);
            document.body.classList.remove("dragging-globe");
          }}
        >
          <sphereGeometry args={[1.22, 72, 48]} />
          <meshStandardMaterial map={texture} roughness={0.93} metalness={0.01} />
        </mesh>
        <mesh scale={1.035}>
          <sphereGeometry args={[1.22, 48, 32]} />
          <meshBasicMaterial color="#5cc7ff" transparent opacity={0.075} side={THREE.BackSide} />
        </mesh>
        <mesh geometry={orbit} rotation={[1.1, 0.14, 0.4]}>
          <meshBasicMaterial color="#a8e8ff" transparent opacity={0.72} />
        </mesh>
        <mesh geometry={orbit} rotation={[0.5, 0.3, -0.9]} scale={[1.05, 1, 1]}>
          <meshBasicMaterial color="#78cfff" transparent opacity={0.48} />
        </mesh>
      </group>
      <Satellite />
    </>
  );
}

export default function EarthCanvas() {
  const [failed, setFailed] = useState(false);
  if (failed) return <EarthFallback />;
  return (
    <div className="earth-canvas" role="img" aria-label="Interactive rotating Earth with an orbiting satellite. Drag to rotate.">
      <Canvas
        camera={{ position: [0, 0, 4.25], fov: 36 }}
        dpr={[1, 1.35]}
        gl={{ antialias: true, alpha: true, powerPreference: "low-power" }}
        onCreated={({ gl }) => {
          gl.setClearColor(0x000000, 0);
          gl.domElement.addEventListener("webglcontextlost", (event) => {
            event.preventDefault();
            setFailed(true);
          });
        }}
      >
        <ambientLight intensity={1.45} />
        <directionalLight position={[-3, 4, 5]} intensity={2.3} color="#f4fbff" />
        <pointLight position={[2, -1, 3]} intensity={0.45} color="#52bbff" />
        <Globe />
      </Canvas>
    </div>
  );
}

export function EarthFallback() {
  return <div className="earth-fallback" role="img" aria-label="Earth texture fallback; 3D graphics unavailable"><img src="/assets/nasa-blue-marble-2048.png" alt="Blue Marble Earth, NASA satellite mosaic" /></div>;
}
