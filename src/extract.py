"""Copy the tables the models need from MySQL into data/raw/*.parquet (read-only session).
Set DATABASE_URL (mysql://user:pass@host:3306/db); use a read replica or the weekly copy, not the live primary."""
import os, sys, urllib.parse, pymysql, pandas as pd
u = urllib.parse.urlparse(os.environ["DATABASE_URL"])
c = pymysql.connect(host=u.hostname, user=u.username, password=urllib.parse.unquote(u.password), database=u.path.lstrip("/"), ssl={"ssl":{}}, read_timeout=600)
c.cursor().execute("SET SESSION TRANSACTION READ ONLY")
Q = {
"deals": "SELECT * FROM deals",
"deals_list": "SELECT * FROM deals_list",
"groups_list": "SELECT * FROM groups_list",
"sub_stages": "SELECT id, company_id, list_id, name FROM deal_sub_stages",
"customers": "SELECT id,name,phone,phone_2,address,city,state,postal_code,notes,created_date,company_id,company_name,referral_source,referral_source_raw,source,sales_rep,remodal_type,project_size,contact_time,remove_and_dispose,improve_offer,sink,when_start,details,compaign_name,adset_name,ad_name,backsplash,kitchen_stove,your_message,attached_file,invalid_lead,assigned_date,deleted_at,parent_id,created_by,email_id,form_name,customer_temperature,qbo_id FROM customers",
"customers_emails": "SELECT * FROM customers_emails",
"users": "SELECT id,name,company_id,created_date,is_employee,is_admin,is_deleted,lead_automation FROM users",
"stage_history": "SELECT * FROM deal_stage_history",
"activities": "SELECT * FROM deal_activities",
"notes": "SELECT * FROM deal_notes",
"cust_history": "SELECT * FROM customers_history",
"quotes": "SELECT id,customer_id,quote_name,quote_type,created_date,sales_rep,company_id,deleted_at,deal_id,status,salesperson_id,created_by,price_list_id,expiration_date,notes,tax_pct,discount_pct,address,current_step,current_revision,signed_at,customer_accepted_option_id,updated_at,discount_amount,qbo_invoice_id,sale_new_deal_id,sale_prior_deal_id,LENGTH(draft_drawing_json) draft_len FROM quotes",
"quote_revisions": "SELECT id,quote_id,revision_number,drawing_json,options_json,totals_json,notes,created_by,created_at,has_cutout FROM quote_revisions",
"quote_emails": "SELECT id,quote_id,revision_number,sent_by,sent_at,view_count,first_viewed_at,last_viewed_at,deactivated_at,form FROM quote_emails",
"quote_email_views": "SELECT * FROM quote_email_views",
"sales": "SELECT id,customer_id,deal_id,seller_id,price,company_id,sale_date,status,cancelled_date,installed_date,square_feet,paid_date FROM sales",
"sales_orders": "SELECT * FROM sales_orders",
"customer_payments": "SELECT id,company_id,customer_id,deal_id,sale_id,method,status,amount_cents,created_at,paid_at FROM customer_payments",
"events": "SELECT id,title,description,location,start_date,end_date,all_day,status,created_user_id,assigned_user_id,sale_id,customer_id,quote_id,calendar_id,created_date,deleted_date,project_id FROM events",
"emails": "SELECT id,subject,body,sent_at,deleted_at,thread_id,sender_user_id,receiver_user_id,sender_email,receiver_email,deal_id,company_id,is_draft,is_automated,message_id FROM emails",
"email_participants": "SELECT * FROM email_participants",
"email_reads": "SELECT message_id, read_at FROM email_reads",
"cloudtalk_sms": "SELECT id,text,direction,status,sender_user_id,created_date,company_id,phone_digits,is_echo,is_automated,media_urls IS NOT NULL AND media_urls<>'' AS has_media FROM cloudtalk_sms",
"ringcentral_sms": "SELECT id,text,direction,status,sender_user_id,created_date,company_id,phone_digits,is_echo,is_automated FROM ringcentral_sms",
"telnyx_sms": "SELECT id,text,direction,status,sender_user_id,created_date,company_id,phone_digits,is_echo,is_automated,delivery_status FROM telnyx_sms",
"provider_calls": """SELECT id,company_id,provider,customer_digits,started_at,
  JSON_UNQUOTE(JSON_EXTRACT(item,'$.Cdr.type')) type, JSON_UNQUOTE(JSON_EXTRACT(item,'$.Cdr.billsec')) billsec,
  JSON_UNQUOTE(JSON_EXTRACT(item,'$.Cdr.talking_time')) talking_time, JSON_UNQUOTE(JSON_EXTRACT(item,'$.Cdr.waiting_time')) waiting_time,
  JSON_UNQUOTE(JSON_EXTRACT(item,'$.Cdr.answered_at')) answered_at, JSON_UNQUOTE(JSON_EXTRACT(item,'$.Cdr.recorded')) recorded,
  JSON_UNQUOTE(JSON_EXTRACT(item,'$.Cdr.is_voicemail')) is_voicemail, JSON_UNQUOTE(JSON_EXTRACT(item,'$.Cdr.user_id')) agent_id,
  JSON_UNQUOTE(JSON_EXTRACT(item,'$.Agent.fullname')) agent_name, LEFT(item,400) item_head FROM provider_calls""",
"phone_calls": "SELECT id,company_id,user_id,direction,status,other_last10,customer_id,deal_id,started_at,answered_at,ended_at,duration_secs,hangup_cause,recording_secs,transcript,ai_note,spam_likely FROM phone_calls",
"telnyx_calls": "SELECT id,from_number,to_number,call_status,call_duration,transcript,created_at,reason FROM telnyx_calls",
"surveys": "SELECT * FROM customer_surveys",
"questionnaire_resp": "SELECT * FROM sales_questionnaire_responses",
"company": "SELECT id,name,address FROM company",
"field_changes": "SELECT id,table_name,row_id,column_name,old_value,new_value,changed_at FROM field_changes",
# --- added 2026-12-21: lead requests, QuickBooks / Slabware invoices, live model predictions, small activity tables
"lead_requests": "SELECT id,company_id,customer_id,kind,source,campaign_name,adset_name,ad_name,form_name,promotion,is_repeat,created_at FROM lead_requests",
"qbo_invoices": """SELECT q.realm_id, c.id company_id, q.qbo_id, q.customer_ref, q.doc_number, q.txn_date, q.created_qbo, q.updated_qbo,
  JSON_UNQUOTE(JSON_EXTRACT(q.body,'$.CustomerRef.name')) cust_name, JSON_UNQUOTE(JSON_EXTRACT(q.body,'$.BillEmail.Address')) email,
  JSON_EXTRACT(q.body,'$.TotalAmt') total, JSON_EXTRACT(q.body,'$.Balance') balance,
  JSON_UNQUOTE(JSON_EXTRACT(q.body,'$.MetaData.CreateTime')) meta_created,
  JSON_UNQUOTE(JSON_EXTRACT(q.body,'$.BillAddr.PostalCode')) bill_zip, JSON_UNQUOTE(JSON_EXTRACT(q.body,'$.BillAddr.Line1')) bill_line1,
  JSON_UNQUOTE(JSON_EXTRACT(q.body,'$.BillAddr.Line2')) bill_line2, JSON_UNQUOTE(JSON_EXTRACT(q.body,'$.ShipAddr.Line1')) ship_line1,
  JSON_UNQUOTE(JSON_EXTRACT(q.body,'$.ClassRef.name')) class_name, JSON_LENGTH(JSON_EXTRACT(q.body,'$.LinkedTxn')) n_linked,
  JSON_LENGTH(JSON_EXTRACT(q.body,'$.Line')) n_lines
  FROM qbo_invoice_copies q LEFT JOIN company c ON c.qbo_realm_id=q.realm_id""",
"deal_predictions": """SELECT id,company_id,deal_id,created_at,requested_by,model_version,probability,verdict,confidence,experiment,
  error IS NOT NULL AS has_error FROM deal_predictions""",
"customer_files": "SELECT id,company_id,customer_id,name,kind,label,file_date,source,created_at FROM customer_files",
"phone_call_points": "SELECT id,company_id,provider,user_id,customer_digits,started_at,talk_seconds,outcome,provider_voicemail FROM phone_call_points",
"telegram_lead_messages": "SELECT id,customer_id,company_id,text,created_at FROM telegram_lead_messages",
"quote_edit_sessions": "SELECT id,company_id,quote_id,user_id,started_at,ended_at FROM quote_edit_sessions",
"quote_prints": "SELECT * FROM quote_prints",
"quote_orders": "SELECT * FROM quote_orders",
"signature_requests": "SELECT id,company_id,customer_id,deal_id,status,created_at,updated_at FROM signature_requests",
"sent_templates": "SELECT id,company_id,kind,template_id,deal_id,customer_id,phone10,sent_at FROM sent_templates",
"scheduled_emails": "SELECT id,template_id,deal_id,list_id,customer_id,user_id,company_id,send_at,status,sent_at,created_at FROM scheduled_emails",
"event_history": "SELECT id,event_id,company_id,action,from_value,to_value,created_by_id,created_at FROM event_history",
"event_comments": "SELECT id,event_id,company_id,content,created_at,deleted_at FROM event_comments",
"calendars": "SELECT id,company_id,name,slug FROM calendars",
"deals_images": "SELECT id,deal_id,created_at,created_by FROM deals_images",
"deals_documents": "SELECT id,deal_id,name,created_at,created_by FROM deals_documents",
"email_attachments": "SELECT id,email_id,content_type,filename,is_inline,created_date FROM email_attachments",
"telnyx_sms_attachments": "SELECT id,telnyx_sms_id,content_type,created_date FROM telnyx_sms_attachments",
"ai_promise_scans": "SELECT id,company_id,user_id,source,source_key,happened_at,customer_digits,customer_email,status,transcript FROM ai_promise_scans",
"ai_promises": "SELECT id,company_id,user_id,source,kind,promised_at,customer_id,customer_digits,title,said,details,due_at,is_appointment,status,created_at FROM ai_promises",
"wins": "SELECT id,company_id,quote_id,deal_id,amount,created_at FROM wins",
"invoices": "SELECT id,company_id,customer_id,quote_id,status,invoice_date,total,created_at,qbo_invoice_id FROM invoices",
"invoice_payments": "SELECT id,company_id,invoice_id,quote_id,amount,payment_date,created_at FROM invoice_payments",
"projects": "SELECT id,company_id,source_deal_id,customer_id,sale_id,quoted_amount,stage_code,created_at FROM projects",
"customer_sources": "SELECT * FROM customer_sources",
}
only = sys.argv[1:]
for k,q in Q.items():
    if only and k not in only: continue
    df = pd.read_sql(q, c)
    for col in df.columns:
        if df[col].dtype == object:
            df[col] = df[col].map(lambda v: v.decode('utf8','replace') if isinstance(v,(bytes,bytearray)) else v)
    df.to_parquet(f"data/raw/{k}.parquet")
    print(k, df.shape, flush=True)
