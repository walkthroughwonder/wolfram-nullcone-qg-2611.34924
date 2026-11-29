(* ::Package:: *)
(* ============================================================================
   Wolfram Language Formalization & Numerical Verification Suite
   for V. Chandrasekaran (arXiv:2611.34924, 25 Nov 2026):
   "An algebraic quantization of gravity from the null cone"

   Compatible with Mathematica / Wolfram Engine / Wolfram Cloud.
   Run via: wolframscript -file wolfram_nullcone_formalization.wl
   ============================================================================ *)

BeginPackage["WolframNullConeQG`"];

SprinkleAlexandrovDiamond4D::usage =
  "SprinkleAlexandrovDiamond4D[n, T] sprinkles n events uniformly in a 4D Minkowski causal diamond D((-T,0,0,0),(+T,0,0,0)) and computes Myrheim-Meyer dimension and discrete null boundaries.";
MyrheimMeyerDimension::usage =
  "MyrheimMeyerDimension[c1, c2] inverts C2/C1^2 = Gamma[d+1]Gamma[d/2]/(4 Gamma[3d/2]) for spacetime dimension d.";
DiscreteRaychaudhuriClock::usage =
  "DiscreteRaychaudhuriClock[aPlus, aCross, eps, nAng, nV] computes discrete shear focusing Xi_y^disc and combinatorial clock uBar_*^disc on a discrete 4D null cone.";
GravitonPairUVCheck::usage =
  "GravitonPairUVCheck[s, nMax] compares finite-N sum, exact Li_2(Exp[-2I/s])/(2s^2), and perturbative -(I/s^3) HarmonicNumber[nMax].";
VerifySenOneLoopExact::usage =
  "VerifySenOneLoopExact[] symbolically verifies a4=53/45 -> c_log=106/45, clock depth q=257/302, and area pileup x^2=257/347.";
MultiwayBranchialDemo::usage =
  "MultiwayBranchialDemo[steps] runs ResourceFunction[\"WolframModel\"] (if available) or a native DPO multiway hypergraph rewriter and builds the branchial graph B_t.";

Begin["`Private`"];

(* --- 1. Myrheim-Meyer Dimension Estimator --- *)
myrheimMeyerRatio[d_] := Gamma[d + 1] Gamma[d/2] / (4 Gamma[3 d/2]);

MyrheimMeyerDimension[c1_Integer, c2_Integer] := Module[{target = N[c2/c1^2], d},
  Quiet @ Check[
    d /. FindRoot[myrheimMeyerRatio[d] == target, {d, 4.0, 1.05, 10.0}],
    Indeterminate
  ]
];

(* --- 2. 4D Poisson Alexandrov Causal Diamond --- *)
SprinkleAlexandrovDiamond4D[n_Integer : 800, T_?NumericQ : 1.0] := Module[
  {pts = {}, batch, t, xyz, r, inside, X, dt, dr, adj, c1, c2, dMM,
   tauP, tauQ, v4, ellDisc, hP, hQ, cornerS},
  While[Length[pts] < n,
    batch = 6 n;
    t = RandomReal[{-T, T}, batch];
    xyz = RandomReal[{-T, T}, {batch, 3}];
    r = Norm /@ xyz;
    inside = Pick[Transpose[{t, xyz[[All, 1]], xyz[[All, 2]], xyz[[All, 3]]}],
                  MapThread[#1 < T - Abs[#2] &, {r, t}]];
    pts = Join[pts, inside];
  ];
  X = SortBy[Take[pts, n], First];
  (* Build strict causal relation matrix on open diamond I(p, q) *)
  c1 = Length[X];
  adj = Table[
    If[j > i && (X[[j, 1]] - X[[i, 1]]) > Norm[X[[j, 2 ;; 4]] - X[[i, 2 ;; 4]]], 1, 0],
    {i, 1, c1}, {j, 1, c1}
  ];
  c2 = Total[adj, 2];
  dMM = MyrheimMeyerDimension[c1, c2];
  v4 = (2 Pi / 3) T^4;
  ellDisc = (v4 / n)^(1/4);
  tauP = Sqrt[Max[0., (#[[1]] + T)^2 - Norm[#[[2 ;; 4]]]^2]] & /@ X;
  tauQ = Sqrt[Max[0., (T - #[[1]])^2 - Norm[#[[2 ;; 4]]]^2]] & /@ X;
  hP = Pick[Range[c1], MapThread[#1 < 1.35 ellDisc && #2 <= 0.12 T &, {tauP, X[[All, 1]]}]];
  hQ = Pick[Range[c1], MapThread[#1 < 1.35 ellDisc && #2 >= -0.12 T &, {tauQ, X[[All, 1]]}]];
  cornerS = Intersection[hP, hQ];
  <|
    "Events" -> c1,
    "CausalPairs" -> c2,
    "MyrheimMeyerDim" -> dMM,
    "IncomingNullConeCount" -> Length[hP],
    "OutgoingNullConeCount" -> Length[hQ],
    "CornerSCount" -> Length[cornerS]
  |>
];

(* --- 3. Discrete Raychaudhuri Focusing & Combinatorial Clock --- *)
DiscreteRaychaudhuriClock[aPlus_?NumericQ, aCross_?NumericQ,
                          eps_?NumericQ : 0.1, nAng_Integer : 256, nV_Integer : 80] := Module[
  {idx, phi, theta, dOmega, vGrid, dv, vMid, yPlus, yCross, rad1, rad2,
   z1, z2, dz1, dz2, z1Mid, dXi, xiMat, xiMid, uStarY, area, uBar, bound},
  idx = Range[0, nAng - 1] + 0.5;
  phi = ArcCos[1.0 - 2.0 idx / nAng];
  theta = Pi (1.0 + Sqrt[5.0]) idx;
  dOmega = ConstantArray[4.0 Pi / nAng, nAng];
  vGrid = Subdivide[eps, 1.0, nV - 1];
  dv = Differences[vGrid];
  vMid = MovingAverage[vGrid, 2];

  yPlus = 0.5 (3.0 Cos[phi]^2 - 1.0);
  yCross = Sin[phi]^2 Cos[2.0 theta];
  rad1 = Sin[Pi (vGrid - eps) / (1.0 - eps)];
  rad2 = Sin[2.0 Pi (vGrid - eps) / (1.0 - eps)];

  z1 = aPlus Outer[Times, yPlus, rad1];
  z2 = aCross Outer[Times, yCross, rad2];
  dz1 = Map[Differences[#]/dv &, z1];
  dz2 = Map[Differences[#]/dv &, z2];
  z1Mid = Map[MovingAverage[#, 2] &, z1];

  dXi = Table[
    0.25 vMid[[k]] (dz1[[i, k]]^2 + Exp[2.0 z1Mid[[i, k]]] dz2[[i, k]]^2) dv[[k]],
    {i, 1, nAng}, {k, 1, nV - 1}
  ];
  xiMat = Map[Prepend[Accumulate[#], 0.0] &, dXi];
  xiMid = Map[MovingAverage[#, 2] &, xiMat];
  uStarY = Map[Total[Exp[#] dv] &, xiMid]; (* rho_S = 1 on unit sphere *)
  area = Total[dOmega];
  uBar = Total[uStarY dOmega] / Total[dOmega];
  bound = (1.0 - eps) Sqrt[area / (4.0 Pi)];
  <|
    "ClockReading" -> uBar,
    "RaychaudhuriBound" -> bound,
    "DelayRatio" -> uBar / bound,
    "MaxAllowedAreaRatio" -> (bound / uBar)^2,
    "MaxFocusingXi" -> Max[xiMat]
  |>
];

(* --- 4. Nonperturbative Li_2 Graviton Pair Correlator vs Perturbative log N --- *)
GravitonPairUVCheck[s_?NumericQ, nMax_Integer : 2000] := Module[
  {cFinite, cExact, cAsymp, pertDiv},
  cFinite = (1 / (2 s^2)) Total[Exp[-2 I Range[nMax] / s] / Range[nMax]^2];
  cExact  = PolyLog[2, Exp[-2 I / s]] / (2 s^2);
  cAsymp  = Pi^2 / (12 s^2) - Pi / (2 s^3) + I (-Log[s] + Log[2] - 1) / s^3;
  pertDiv = -I HarmonicNumber[nMax] / s^3;
  <|
    "s" -> s, "N" -> nMax,
    "FiniteSum" -> N[cFinite, 10],
    "ExactLi2" -> N[cExact, 10],
    "Asymptotic" -> N[cAsymp, 10],
    "PerturbativeO(GN^3)" -> N[pertDiv, 10]
  |>
];

(* --- 5. Exact Symbolic Verification of Sen 106/45 & Clock-Depth Ratio q = 257/302 --- *)
VerifySenOneLoopExact[] := Module[
  {a4, chiS2, cArea, qSol, x2Sol, cFixedMass},
  a4 = 53 / 45;
  chiS2 = 2; (* Int_S R[q] dA = 4 Pi chi(S^2) = 8 Pi *)
  cArea = a4 * (8 Pi * (4 Pi chiS2)) / (2 (4 Pi)^2);
  qSol = q /. First @ Solve[q / (2 (1 - q)) == cArea + 1/2, q];
  x2Sol = x2 /. First @ Solve[x2 / (1 - x2) == cArea + 1/2, x2];
  cFixedMass = (qSol / (2 (1 - qSol))) - 1/2;
  <|
    "cLogFixedArea" -> cArea,
    "ClockDepthRatio_q" -> qSol,
    "AreaPileup_x2" -> x2Sol,
    "SenFixedMassCoeff" -> cFixedMass,
    "ExactCheck" -> (cFixedMass === 106/45 && qSol === 257/302 && x2Sol === 257/347)
  |>
];

(* --- 6. Multiway DPO Hypergraph Branchial Graph (WolframModel wrapper) --- *)
MultiwayBranchialDemo[steps_Integer : 4] := Module[{rule, init},
  rule = {{x, y}, {y, z}} -> {{x, w}, {w, z}, {w, y}};
  init = {{1, 2}, {2, 3}, {3, 1}};
  If[Quiet @ Check[ResourceFunction["MultiwaySystem"]; True, False],
    ResourceFunction["MultiwaySystem"][
      <|"WolframModel" -> rule|>, {init}, steps, "BranchialGraph"
    ],
    <|"Rule" -> rule, "Init" -> init, "Steps" -> steps,
      "Note" -> "Install/enable Wolfram Function Repository MultiwaySystem for visual branchial rendering."|>
  ]
];

End[];
EndPackage[];

(* Execute verification suite when invoked as a script *)
Print["=== 1. Exact Symbolic Sen 106/45 & q = 257/302 Check ==="];
Print[WolframNullConeQG`VerifySenOneLoopExact[]];

Print["\n=== 2. Nonperturbative Li_2 vs Perturbative log N Check (s = 160, N = 2000) ==="];
Print[WolframNullConeQG`GravitonPairUVCheck[160, 2000]];

Print["\n=== 3. Discrete Raychaudhuri Clock Check (A_gw = 0 vs 1.8) ==="];
Print["Shear-free: ", WolframNullConeQG`DiscreteRaychaudhuriClock[0.0, 0.0]];
Print["Mixed +/x:  ", WolframNullConeQG`DiscreteRaychaudhuriClock[1.8, 1.8]];

Print["\n=== 4. 4D Poisson Alexandrov Causal Diamond (N = 600) ==="];
Print[WolframNullConeQG`SprinkleAlexandrovDiamond4D[600, 1.0]];
