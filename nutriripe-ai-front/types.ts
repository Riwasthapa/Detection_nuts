
export enum RipenessLevel {
  UNRIPE = 'Unripe',
  NEARLY_RIPE = 'Nearly Ripe',
  RIPE = 'Ripe',
  OVERRIPE = 'Overripe',
  UNKNOWN = 'Unknown'
}

export interface AnalysisResult {
  nutType: string;
  ripenessLevel: RipenessLevel;
  confidence: number;
  observations: string[];
  recommendation: string;
}

export interface User {
  email: string;
  isLoggedIn: boolean;
}
