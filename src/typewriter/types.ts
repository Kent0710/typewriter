export interface TypewriterConstants {
  platenY: number;
  platenZ: number;
  platenR: number;
  paperR: number;
  strikeTheta: number;
  leaveTheta: number;
  rearTheta: number;
  strikeY: number;
  strikeZ: number;
  arcZ: number;
  arcR: number;
  lBar: number;
  typebarRestRotX: number;
  typebarStrikeRotX: number;
  paperWidth: number;
  paperLength: number;
  marginX: number;
  maxCols: number;
  charPitch: number;
  linePitch: number;
  topMargin: number;
  initialFeed: number;
  maxLines: number;
}

export interface KeyConfig {
  code: string;
  primary: string;
  shifted: string;
  isPrintable: boolean;
  row: number;
  x: number;
  tileCol: number;
  tileRow: number;
  typebarIndex: number;
}

export interface TypewriterConfig {
  constants: TypewriterConstants;
  keys: KeyConfig[];
}
