"""
Log Data Generator for Anomaly Detection
Generates realistic system logs with both normal and anomalous patterns
"""

import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import random

# Set random seed for reproducibility
np.random.seed(42)
random.seed(42)


class LogDataGenerator:
    """Generate realistic system log data with anomalies"""
    
    def __init__(self, n_samples=10000, anomaly_ratio=0.1):
        """
        Initialize the log generator
        
        Args:
            n_samples: Total number of log entries to generate
            anomaly_ratio: Proportion of anomalous logs (default: 10%)
        """
        self.n_samples = n_samples
        self.n_anomalies = int(n_samples * anomaly_ratio)
        self.n_normal = n_samples - self.n_anomalies
        
        # Common usernames
        self.normal_users = [
            'admin', 'john.doe', 'jane.smith', 'bob.wilson', 'alice.brown',
            'mike.johnson', 'sarah.davis', 'tom.miller', 'emma.garcia', 'david.lee'
        ]
        
        # Suspicious usernames for anomalies
        self.suspicious_users = [
            'root', 'guest', 'test', 'anonymous', 'unknown', 'sqlinjection',
            'admin123', 'administrator', 'system', 'service'
        ]
        
        # Normal IP ranges (e.g., internal network)
        self.normal_ip_ranges = [
            '192.168.1.', '192.168.2.', '10.0.0.', '10.0.1.'
        ]
        
        # Suspicious IP ranges (e.g., external/unknown sources)
        self.suspicious_ips = [
            '185.220.101.', '45.142.212.', '23.129.64.', '91.203.5.',
            '198.98.57.', '104.244.72.', '162.247.74.', '94.142.241.'
        ]
        
        # HTTP status codes
        self.normal_status_codes = [200, 201, 204, 301, 302, 304]
        self.error_status_codes = [400, 401, 403, 404, 500, 502, 503]
    
    def generate_timestamp(self, index, is_anomaly=False):
        """Generate timestamps with clustering for anomalies"""
        start_date = datetime.now() - timedelta(days=30)
        
        if is_anomaly and random.random() > 0.5:
            # Anomalies often occur in bursts at unusual times (e.g., 2-4 AM)
            base_time = start_date + timedelta(
                days=random.randint(0, 30),
                hours=random.choice([2, 3, 4, 22, 23]),  # Unusual hours
                minutes=random.randint(0, 59),
                seconds=random.randint(0, 59)
            )
        else:
            # Normal logs distributed throughout the day
            base_time = start_date + timedelta(
                days=random.randint(0, 30),
                hours=random.randint(6, 22),  # Normal business hours
                minutes=random.randint(0, 59),
                seconds=random.randint(0, 59)
            )
        
        return base_time
    
    def generate_normal_logs(self):
        """Generate normal log entries"""
        logs = []
        
        for i in range(self.n_normal):
            log = {
                'timestamp': self.generate_timestamp(i, is_anomaly=False),
                'source_ip': random.choice(self.normal_ip_ranges) + str(random.randint(10, 254)),
                'user': random.choice(self.normal_users),
                'response_time': np.random.normal(200, 50),  # Normal: ~200ms
                'bytes_sent': int(np.random.normal(5000, 1500)),  # Normal: ~5KB
                'login_attempts': random.choices([1, 2, 3], weights=[0.8, 0.15, 0.05])[0],
                'status_code': random.choice(self.normal_status_codes),
                'is_anomaly': 0  # Ground truth label
            }
            
            # Ensure positive values
            log['response_time'] = max(50, log['response_time'])
            log['bytes_sent'] = max(100, log['bytes_sent'])
            
            logs.append(log)
        
        return logs
    
    def generate_anomalous_logs(self):
        """Generate anomalous log entries"""
        logs = []
        
        anomaly_types = [
            'brute_force', 'sql_injection', 'ddos', 'data_exfiltration',
            'suspicious_access', 'unusual_timing', 'port_scan'
        ]
        
        for i in range(self.n_anomalies):
            anomaly_type = random.choice(anomaly_types)
            
            # Base anomalous log
            log = {
                'timestamp': self.generate_timestamp(i, is_anomaly=True),
                'source_ip': random.choice(self.suspicious_ips) + str(random.randint(1, 254)),
                'user': random.choice(self.suspicious_users),
                'response_time': 200,
                'bytes_sent': 5000,
                'login_attempts': 1,
                'status_code': 200,
                'is_anomaly': 1  # Ground truth label
            }
            
            # Modify based on anomaly type
            if anomaly_type == 'brute_force':
                log['login_attempts'] = random.randint(5, 50)  # Multiple failed attempts
                log['status_code'] = random.choice([401, 403])
                log['response_time'] = np.random.normal(100, 30)
                log['bytes_sent'] = int(np.random.normal(500, 100))
            
            elif anomaly_type == 'sql_injection':
                log['user'] = random.choice(['admin\'--', 'admin\' OR \'1\'=\'1', 'test; DROP TABLE'])
                log['response_time'] = np.random.normal(1000, 200)  # Slow queries
                log['status_code'] = random.choice([500, 400])
                log['bytes_sent'] = int(np.random.normal(10000, 2000))
            
            elif anomaly_type == 'ddos':
                log['response_time'] = np.random.normal(5000, 1000)  # Very slow
                log['status_code'] = random.choice([503, 502, 500])
                log['bytes_sent'] = int(np.random.normal(100, 50))  # Small responses
                log['login_attempts'] = random.randint(1, 3)
            
            elif anomaly_type == 'data_exfiltration':
                log['bytes_sent'] = int(np.random.normal(500000, 100000))  # Large data transfer
                log['response_time'] = np.random.normal(3000, 500)
                log['status_code'] = 200
                log['user'] = random.choice(self.normal_users)  # Compromised account
            
            elif anomaly_type == 'suspicious_access':
                log['source_ip'] = random.choice(self.suspicious_ips) + str(random.randint(1, 254))
                log['status_code'] = random.choice([403, 401])
                log['response_time'] = np.random.normal(150, 50)
                log['login_attempts'] = random.randint(1, 5)
            
            elif anomaly_type == 'unusual_timing':
                # Access at unusual times (already handled in timestamp)
                log['user'] = random.choice(self.normal_users)
                log['response_time'] = np.random.normal(200, 50)
                log['bytes_sent'] = int(np.random.normal(5000, 1500))
            
            elif anomaly_type == 'port_scan':
                log['response_time'] = np.random.normal(50, 20)  # Fast scanning
                log['status_code'] = random.choice([404, 403])
                log['bytes_sent'] = int(np.random.normal(200, 50))  # Small responses
                log['login_attempts'] = 0
            
            # Ensure positive values
            log['response_time'] = max(10, log['response_time'])
            log['bytes_sent'] = max(10, log['bytes_sent'])
            
            logs.append(log)
        
        return logs
    
    def generate(self):
        """Generate complete dataset with normal and anomalous logs"""
        print(f"Generating {self.n_samples} log entries...")
        print(f"  - Normal logs: {self.n_normal}")
        print(f"  - Anomalous logs: {self.n_anomalies}")
        
        # Generate logs
        normal_logs = self.generate_normal_logs()
        anomalous_logs = self.generate_anomalous_logs()
        
        # Combine and shuffle
        all_logs = normal_logs + anomalous_logs
        random.shuffle(all_logs)
        
        # Create DataFrame
        df = pd.DataFrame(all_logs)
        
        # Sort by timestamp
        df = df.sort_values('timestamp').reset_index(drop=True)
        
        # Add some missing values (realistic scenario)
        missing_indices = np.random.choice(df.index, size=int(0.02 * len(df)), replace=False)
        for idx in missing_indices:
            col = random.choice(['response_time', 'bytes_sent'])
            df.loc[idx, col] = np.nan
        
        print(f"\nDataset generated successfully!")
        print(f"Shape: {df.shape}")
        print(f"Anomaly rate: {df['is_anomaly'].mean():.2%}")
        print(f"Missing values: {df.isnull().sum().sum()}")
        
        return df


def main():
    """Main function to generate and save log data"""
    # Generate data
    generator = LogDataGenerator(n_samples=10000, anomaly_ratio=0.1)
    df = generator.generate()
    
    # Save to CSV
    output_file = 'logs.csv'
    df.to_csv(output_file, index=False)
    print(f"\nData saved to: {output_file}")
    
    # Display sample
    print("\n" + "="*80)
    print("Sample of generated logs:")
    print("="*80)
    print(df.head(10).to_string())
    
    print("\n" + "="*80)
    print("Dataset Statistics:")
    print("="*80)
    print(df.describe())
    
    print("\n" + "="*80)
    print("Anomaly Distribution:")
    print("="*80)
    print(df['is_anomaly'].value_counts())
    print(f"\nPercentage of anomalies: {df['is_anomaly'].mean():.2%}")


if __name__ == "__main__":
    main()
