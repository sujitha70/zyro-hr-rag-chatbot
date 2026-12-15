-- Seed data for the sample HR database. Made-up records, not real people.

INSERT INTO employees VALUES
 ('EMP-1001','Priya Sharma','priya.sharma@zyrodynamics.example','+91 98765 43210','Engineering','G3','Hyderabad','2021-06-14',NULL),
 ('EMP-1002','Arjun Reddy','arjun.reddy@zyrodynamics.example','+91 90123 45678','Engineering','G4','Hyderabad','2019-02-04','EMP-1001'),
 ('EMP-1003','Sneha Kulkarni','sneha.kulkarni@zyrodynamics.example','+91 99887 76655','People Operations','G2','Pune','2023-08-21','EMP-1001'),
 ('EMP-1004','Rahul Verma','rahul.verma@zyrodynamics.example','+91 91234 56789','Sales','G3','Bengaluru','2020-11-09','EMP-1001'),
 ('EMP-1005','Meera Iyer','meera.iyer@zyrodynamics.example','+91 98450 12345','Finance','G5','Chennai','2017-03-27',NULL);

INSERT INTO policies VALUES
 ('POL-01','leave','Earned leave entitlement','18 days of earned leave per calendar year, credited monthly, carried forward up to 30 days.','G1-G5','02_Leave_Policy.pdf'),
 ('POL-02','leave','Casual and sick leave','12 casual leave days and 10 sick leave days per year. Sick leave over 2 days needs a medical certificate.','G1-G5','02_Leave_Policy.pdf'),
 ('POL-03','wfh','Work from home','Up to 8 work-from-home days per month, requested a day in advance through the manager.','G1-G5','03_Work_From_HOME_Policy.pdf'),
 ('POL-04','compensation','Grade bands','G1 4-7 LPA, G2 7-12 LPA, G3 12-18 LPA, G4 18-26 LPA, G5 26-35 LPA.','G1-G5','06_Compensation_and_Benefits_Policy.pdf'),
 ('POL-05','travel','Domestic travel allowance','Economy class flights; hotel limit Rs 4,500 per night in metro cities, Rs 3,000 elsewhere.','G1-G5','10_Travel_and_Expense_Policy.pdf'),
 ('POL-06','onboarding','Probation period','Six-month probation for new joiners; confirmation after a performance review at month five.','G1-G3','09_Onboarding_and_Separation_Policy.pdf'),
 ('POL-07','posh','POSH committee','Internal committee with an external member; complaints can be filed within 3 months of the incident.','G1-G5','08_Prevention_of_Sexual_Harassment_Policy.pdf'),
 ('POL-08','it_security','Device and data rules','Company laptops only, full-disk encryption, no client data on personal devices or public cloud drives.','G1-G5','07_IT_and_Data_Security_Policy.pdf');

INSERT INTO leave_balances VALUES
 ('EMP-1001','earned',18,6,2026),
 ('EMP-1001','casual',12,4,2026),
 ('EMP-1001','sick',10,1,2026),
 ('EMP-1002','earned',18,9,2026),
 ('EMP-1002','casual',12,7,2026),
 ('EMP-1002','sick',10,2,2026),
 ('EMP-1003','earned',18,3,2026),
 ('EMP-1003','casual',12,2,2026),
 ('EMP-1004','earned',18,11,2026),
 ('EMP-1005','earned',22,5,2026);
